"""Integration test: /call/join-verify gated on a passed 2-dot gaze session.

Guards the behavior change introduced with the gaze-following feature:
join-verify must succeed once a referenced gaze session has passed every
dot, and must fail (the neutral refusal; reason gaze_check_failed in the
server log) for any session that hasn't
(missing, unknown, incomplete, or containing a failed dot).

The gaze sessions here are seeded directly via sessions.create_gaze_session()
+ sessions.record_gaze_result() rather than driven through real CV frames,
because the current cv_engine stub can't yet produce a genuine pass (see
cv_engine.py's docstring note — extract_landmarks() doesn't emit iris
landmarks 468-477 yet). That's the right boundary for this test anyway: the
CV pass/fail math itself is already covered in test_gaze.py; this test is
about the join-verify GATING logic end to end through the real endpoint.
"""
import pytest
from fastapi.testclient import TestClient

import api.main as m
import sessions
from auth_jwt import issue_token
from _helpers import FRAME, patch_encoder


@pytest.fixture()
def client(join_without_occlusion):
    return TestClient(m.app)


def _passed_gaze_session(phone, dot_count=2):
    session_id, session = sessions.create_gaze_session(phone=phone, dot_count=dot_count)
    for i in range(dot_count):
        sessions.record_gaze_result(session, i, True)
    return session_id


def test_join_verify_succeeds_end_to_end_with_passed_gaze_session(client, monkeypatch):
    token = issue_token("1111222233")
    headers = {"Authorization": f"Bearer {token}"}
    m.users_collection.insert_one({
        "phone": "1111222233", "name": "Alice", "face_encoding": [0.1] * 128,
    })

    gaze_session_id = _passed_gaze_session("1111222233", dot_count=2)
    # Face match is covered in test_join_face_match.py; here the encoder
    # simply reports the enrolled face.
    patch_encoder(monkeypatch)

    r = client.post("/call/join-verify", headers=headers, json={
        "frames": [FRAME] * 3,
        "gaze_session_id": gaze_session_id,
    })

    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert "call_token" in body and body["call_token"]
    assert m.CALL_TOKENS[body["call_token"]]["name"] == "Alice"
    assert m.CALL_TOKENS[body["call_token"]]["room_id"] is None


def test_join_verify_rejects_missing_enrollment(client):
    token = issue_token("2222333344")
    headers = {"Authorization": f"Bearer {token}"}
    gaze_session_id = _passed_gaze_session("2222333344", dot_count=2)

    response = client.post("/call/join-verify", headers=headers, json={
        "frames": [],
        "gaze_session_id": gaze_session_id,
    })

    assert response.status_code == 404
    assert response.json() == {"detail": "not_enrolled"}


def test_join_verify_fails_with_no_gaze_session_id(client):
    token = issue_token("4444555566")
    headers = {"Authorization": f"Bearer {token}"}

    r = client.post("/call/join-verify", headers=headers, json={"frames": []})

    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is False
    assert body == m._join_refused("gaze_check_failed")
    assert "call_token" not in body


def test_join_verify_fails_with_unknown_gaze_session_id(client):
    token = issue_token("1212121212")
    headers = {"Authorization": f"Bearer {token}"}

    r = client.post("/call/join-verify", headers=headers, json={
        "frames": [],
        "gaze_session_id": "does-not-exist",
    })

    body = r.json()
    assert body["ok"] is False
    assert body == m._join_refused("gaze_check_failed")


def test_join_verify_fails_with_incomplete_gaze_session(client):
    """Only one of two dots verified — gaze_step_passed() must still be False."""
    token = issue_token("7777888899")
    headers = {"Authorization": f"Bearer {token}"}

    session_id, session = sessions.create_gaze_session(phone="7777888899", dot_count=2)
    sessions.record_gaze_result(session, 0, True)

    r = client.post("/call/join-verify", headers=headers, json={
        "frames": [],
        "gaze_session_id": session_id,
    })

    body = r.json()
    assert body["ok"] is False
    assert body == m._join_refused("gaze_check_failed")


def test_join_verify_fails_when_a_dot_failed(client):
    token = issue_token("1010101010")
    headers = {"Authorization": f"Bearer {token}"}

    session_id, session = sessions.create_gaze_session(phone="1010101010", dot_count=2)
    sessions.record_gaze_result(session, 0, True)
    sessions.record_gaze_result(session, 1, False)

    r = client.post("/call/join-verify", headers=headers, json={
        "frames": [],
        "gaze_session_id": session_id,
    })

    body = r.json()
    assert body["ok"] is False
    assert body == m._join_refused("gaze_check_failed")


def test_join_verify_fails_with_action_prompt_session_id(client):
    """A regular (non-gaze) session id must not satisfy the gate."""
    token = issue_token("1313131313")
    headers = {"Authorization": f"Bearer {token}"}

    action_session_id, _ = sessions.create_session(phone="1313131313", prompt_count=3)

    r = client.post("/call/join-verify", headers=headers, json={
        "frames": [],
        "gaze_session_id": action_session_id,
    })

    body = r.json()
    assert body["ok"] is False
    assert body == m._join_refused("gaze_check_failed")


def test_join_verify_fails_with_expired_gaze_session(client):
    token = issue_token("1414141414")
    headers = {"Authorization": f"Bearer {token}"}

    gaze_session_id = _passed_gaze_session("1414141414", dot_count=2)
    sessions.SESSIONS[gaze_session_id]["created"] -= sessions.SESSION_TIMEOUT_SECONDS + 1

    r = client.post("/call/join-verify", headers=headers, json={
        "frames": [],
        "gaze_session_id": gaze_session_id,
    })

    body = r.json()
    assert body["ok"] is False
    assert body == m._join_refused("gaze_check_failed")


# ── One-time claim (ported from deepshield-updates) ──────────────────────────

def test_a_passed_gaze_session_admits_exactly_one_join(client, monkeypatch):
    token = issue_token("1212343456")
    headers = {"Authorization": f"Bearer {token}"}
    m.users_collection.insert_one({
        "phone": "1212343456", "name": "Una", "face_encoding": [0.1] * 128,
    })
    patch_encoder(monkeypatch)
    gaze_session_id = _passed_gaze_session("1212343456")
    body = {"frames": [FRAME] * 3, "gaze_session_id": gaze_session_id}

    first = client.post("/call/join-verify", headers=headers, json=body)
    assert first.json()["ok"] is True

    second = client.post("/call/join-verify", headers=headers, json=body)
    assert second.status_code == 200
    assert second.json()["ok"] is False
    assert "call_token" not in second.json()


def test_a_failed_join_still_consumes_the_gaze_session(client, monkeypatch):
    token = issue_token("1313454567")
    headers = {"Authorization": f"Bearer {token}"}
    m.users_collection.insert_one({
        "phone": "1313454567", "name": "Vic", "face_encoding": [0.1] * 128,
    })
    gaze_session_id = _passed_gaze_session("1313454567")

    # First use: no face in the frames, so the face match fails.
    patch_encoder(monkeypatch, face_count=0)
    first = client.post("/call/join-verify", headers=headers, json={
        "frames": [FRAME] * 3, "gaze_session_id": gaze_session_id,
    })
    assert first.json()["ok"] is False

    # Second use with a now-matching face: still refused, the claim was spent.
    patch_encoder(monkeypatch)
    second = client.post("/call/join-verify", headers=headers, json={
        "frames": [FRAME] * 3, "gaze_session_id": gaze_session_id,
    })
    assert second.json()["ok"] is False
    assert sessions.SESSIONS[gaze_session_id]["join_consumed"] is True


def test_another_users_gaze_session_is_refused_and_not_consumed(client):
    owner_session = _passed_gaze_session("1414565678")
    token = issue_token("1515676789")
    r = client.post("/call/join-verify", headers={"Authorization": f"Bearer {token}"},
                    json={"frames": [], "gaze_session_id": owner_session})
    assert r.status_code == 403
    assert not sessions.SESSIONS[owner_session].get("join_consumed")


def test_claim_is_atomic_under_concurrency():
    import threading

    session_id = _passed_gaze_session("1616787890")
    results = []
    barrier = threading.Barrier(8)

    def claim():
        barrier.wait()
        results.append(sessions.claim_gaze_session_for_join(session_id, "1616787890"))

    threads = [threading.Thread(target=claim) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results.count(True) == 1


def test_an_unpassed_session_is_not_claimed():
    session_id, session = sessions.create_gaze_session(phone="1717898901", dot_count=2)
    sessions.record_gaze_result(session, 0, True)
    assert sessions.claim_gaze_session_for_join(session_id, "1717898901") is False
    assert not session.get("join_consumed")
