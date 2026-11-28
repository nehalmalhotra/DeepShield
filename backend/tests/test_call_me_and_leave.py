"""GET /call/me (self-state) and the idempotent leave route."""
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import api.main as main
import rooms

PHONE = "9876543210"


@pytest.fixture(autouse=True)
def clear_state():
    rooms.ROOMS.clear()
    rooms._MEMBER_ROOMS.clear()
    main.CALL_TOKENS.clear()
    yield
    rooms.ROOMS.clear()
    rooms._MEMBER_ROOMS.clear()
    main.CALL_TOKENS.clear()


@pytest.fixture()
def client():
    return TestClient(main.app)


def _call_token(token="me-test-token", phone=PHONE, name="Alice", member_id="mid-me"):
    tracker = main.EscalationTracker()
    main.CALL_TOKENS[token] = {
        "phone": phone,
        "member_id": member_id,
        "name": name,
        "room_id": None,
        "created": main.time.time(),
        "tracker": tracker,
        "challenge_prompt": None,
        "challenge_started_at": None,
        "next_challenge_at": None,
        "last_liveness_challenge_status": "passed",
        "revoked": False,
    }
    return token


def auth(token):
    return {"Authorization": f"Bearer {token}"}


# ── /call/me ────────────────────────────────────────────────────────────────

def test_call_me_reports_a_fresh_session(client):
    token = _call_token()

    body = client.get("/call/me", headers=auth(token)).json()

    assert body == {
        "name": "Alice",
        "phone_masked": "******3210",
        "member_id": "mid-me",
        "room_id": None,
        "state": "unknown",
        "score": None,
        "challenge_pending": False,
        "liveness_status": "passed",
        "visual_deepfake_detection_status": "not_implemented",
        "revoked": False,
    }


def test_call_me_reports_room_state_score_and_pending_challenge(client):
    token = _call_token()
    room_id = client.post("/call/rooms", headers=auth(token)).json()["room_id"]
    main.CALL_TOKENS[token]["next_challenge_at"] = main.time.time()

    with client.websocket_connect(f"/call/monitor?token={token}") as websocket:
        websocket.receive_json()  # room_snapshot
        websocket.receive_json()  # monitoring_snapshot
        assert websocket.receive_json()["state"] == "unknown"
        assert websocket.receive_json()["type"] in {"challenge", "occlusion_challenge"}

        body = client.get("/call/me", headers=auth(token)).json()

    assert body["room_id"] == room_id
    assert body["state"] == "unknown"
    assert body["score"] is None
    assert body["challenge_pending"] is True
    assert body["revoked"] is False


def test_call_me_answers_200_with_revoked_true_for_a_revoked_token(client, monkeypatch):
    monkeypatch.setattr(
        main, "_select_live_challenge_prompt", lambda _session: "blink_smile",
    )
    token = _call_token()
    client.post("/call/rooms", headers=auth(token))
    main.CALL_TOKENS[token]["next_challenge_at"] = main.time.time()

    websocket = client.websocket_connect(f"/call/monitor?token={token}")
    websocket.__enter__()
    try:
        websocket.receive_json()  # room_snapshot
        websocket.receive_json()  # monitoring_snapshot
        assert websocket.receive_json()["state"] == "unknown"
        websocket.receive_json()  # challenge
        websocket.send_json({"type": "challenge_response", "frames": []})
        failed = websocket.receive_json()
        assert failed["state"] == "unknown"
        assert failed["liveness_status"] == "failed"
        with pytest.raises(WebSocketDisconnect):
            websocket.receive_json()
    finally:
        try:
            websocket.__exit__(None, None, None)
        except Exception:
            pass

    response = client.get("/call/me", headers=auth(token))

    # 200, not 401: the client has to learn *why* it is locked out.
    assert response.status_code == 200
    assert response.json()["revoked"] is True
    assert response.json()["state"] == "unknown"
    # Everything else still 401s on that token.
    assert client.post("/call/rooms", headers=auth(token)).status_code == 401


def test_call_me_rejects_unknown_and_missing_tokens(client):
    assert client.get("/call/me").status_code == 401
    assert client.get("/call/me", headers=auth("nope")).status_code == 401


# ── idempotent leave ────────────────────────────────────────────────────────

def test_leave_succeeds_for_a_room_the_caller_is_in(client):
    token = _call_token()
    room_id = client.post("/call/rooms", headers=auth(token)).json()["room_id"]

    response = client.post(f"/call/rooms/{room_id}/leave", headers=auth(token))

    assert response.status_code == 200
    assert response.json() == {"ok": True}
    assert rooms.ROOMS[room_id]["members"] == {}
    assert client.get("/call/me", headers=auth(token)).json()["room_id"] is None


def test_leave_is_idempotent(client):
    token = _call_token()
    room_id = client.post("/call/rooms", headers=auth(token)).json()["room_id"]

    first = client.post(f"/call/rooms/{room_id}/leave", headers=auth(token))
    second = client.post(f"/call/rooms/{room_id}/leave", headers=auth(token))

    assert first.status_code == second.status_code == 200
    assert second.json() == {"ok": True}


def test_leave_succeeds_for_an_unknown_room(client):
    token = _call_token()

    response = client.post("/call/rooms/ZZZZZZ/leave", headers=auth(token))

    assert response.status_code == 200
    assert response.json() == {"ok": True}


def test_leave_succeeds_for_a_room_the_caller_was_never_in(client):
    owner = _call_token("owner-token", member_id="mid-owner")
    outsider = _call_token("outsider-token", phone="9123456780", name="Bob", member_id="mid-bob")
    room_id = client.post("/call/rooms", headers=auth(owner)).json()["room_id"]

    response = client.post(f"/call/rooms/{room_id}/leave", headers=auth(outsider))

    assert response.status_code == 200
    assert response.json() == {"ok": True}
    # The owner is untouched.
    assert "mid-owner" in rooms.ROOMS[room_id]["members"]
