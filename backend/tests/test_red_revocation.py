"""A failed liveness challenge is terminal for a call token.

Liveness failure sends a failure status, tells the room, revokes the token and
closes the monitor socket with 4403 without changing detector state. The revoked token is then dead for the
monitor socket (4403 rather than 4401) and for the room REST routes (401).
Recovery is a fresh /call/join-verify: a new gaze gate and token with detector
state unknown -- and re-joining the room the old token was in replaces
that member's entry instead of adding a second one.
"""
from datetime import datetime, timezone

import pytest
import numpy as np
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import api.main as main
from test_support import stub_face_pipeline
import rooms
import sessions
from auth_jwt import issue_token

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


@pytest.fixture(autouse=True)
def choose_facial_challenge(monkeypatch):
    monkeypatch.setattr(
        main, "_select_live_challenge_prompt", lambda _session: "blink_smile",
    )


def _seed_enrolled_user(phone=PHONE, name="Alice", member_id="mid-red"):
    """One users_collection record with a known member_id, so a hand-built
    call token and a real /call/join-verify resolve to the SAME member."""
    now = datetime.now(timezone.utc)
    fields = {
        "name": name,
        "face_encoding": [0.1] * 128,
        "member_id": member_id,
        "identity_verification": {
            "status": "verified",
            "checks_passed": 3,
            "checks_required": 3,
            "verified_at": now,
        },
        "enrollment_consent": {
            "version": main.ENROLLMENT_CONSENT_VERSION,
            "consented_at": now,
        },
    }
    if main.users_collection.find_one({"phone": phone}) is None:
        main.users_collection.insert_one({"phone": phone, **fields})
    else:
        main.users_collection.update_one({"phone": phone}, {"$set": fields})
    return member_id


def _call_token(token="red-test-token", phone=PHONE, name="Alice"):
    tracker = main.EscalationTracker()
    main.CALL_TOKENS[token] = {
        "phone": phone,
        "member_id": "mid-red",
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


def _drive_to_liveness_failure(client, token):
    call_session = main.CALL_TOKENS[token]
    if call_session.get("room_id") is None:
        room_id = rooms.create_room()
        rooms.join_room(room_id, call_session["member_id"], PHONE, call_session["name"])
        call_session["room_id"] = room_id
    call_session["next_challenge_at"] = main.time.time()

    websocket = client.websocket_connect(f"/call/monitor?token={token}")
    websocket.__enter__()
    try:
        assert websocket.receive_json()["type"] == "room_snapshot"
        assert websocket.receive_json()["type"] == "monitoring_snapshot"
        assert websocket.receive_json()["state"] == "unknown"
        assert websocket.receive_json()["type"] == "challenge"
        websocket.send_json({"type": "challenge_response", "frames": []})
        failed = websocket.receive_json()
        assert failed["state"] == "unknown"
        assert failed["liveness_status"] == "failed"

        with pytest.raises(WebSocketDisconnect) as exc_info:
            websocket.receive_json()
        assert exc_info.value.code == 4403
    finally:
        try:
            websocket.__exit__(None, None, None)
        except Exception:
            pass


def test_red_closes_the_socket_with_4403_and_revokes_the_token(client):
    token = _call_token()

    _drive_to_liveness_failure(client, token)

    # The record is kept, flagged revoked, and no longer resolves.
    assert main.CALL_TOKENS[token]["revoked"] is True
    assert main.get_call_session(token) is None
    assert main.get_call_session(token, include_revoked=True) is not None


def test_reconnecting_with_a_revoked_token_is_also_4403(client):
    token = _call_token()
    _drive_to_liveness_failure(client, token)

    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect(f"/call/monitor?token={token}"):
            pass

    assert exc_info.value.code == 4403


def test_room_routes_treat_a_revoked_token_as_unauthorized(client):
    token = _call_token()
    room_id = client.post(
        "/call/rooms", headers={"Authorization": f"Bearer {token}"},
    ).json()["room_id"]

    _drive_to_liveness_failure(client, token)

    headers = {"Authorization": f"Bearer {token}"}
    assert client.get(f"/call/rooms/{room_id}", headers=headers).status_code == 401
    joined = client.post(f"/call/rooms/{room_id}/join", headers=headers)
    assert joined.status_code == 401
    assert joined.json() == {"detail": "invalid_call_token"}


def test_fresh_join_verify_replaces_the_revoked_entry_in_the_same_room(client, monkeypatch):
    _seed_enrolled_user()
    token = _call_token()
    room_id = client.post(
        "/call/rooms", headers={"Authorization": f"Bearer {token}"},
    ).json()["room_id"]

    _drive_to_liveness_failure(client, token)

    # Recovery: a brand-new gaze gate + join-verify mints a fresh token.
    gaze_session_id, gaze_session = sessions.create_gaze_session(phone=PHONE, dot_count=2)
    for i in range(2):
        sessions.reveal_gaze(gaze_session_id, i)
        sessions.record_gaze_result(gaze_session, i, True, step_encoding=[0.1] * 128)
    monkeypatch.setattr(
        main, "_decode_frame",
        lambda _data: np.zeros((8, 8, 3), dtype=np.uint8),
    )
    stub_face_pipeline(monkeypatch, main, lambda _frame: [0.1] * 128)

    response = client.post(
        "/call/join-verify",
        headers={"Authorization": f"Bearer {issue_token(PHONE, 'Alice')}"},
        json={"frames": ["fresh-join-frame"], "gaze_session_id": gaze_session_id},
    )
    new_token = response.json()["call_token"]

    assert new_token != token
    assert main.CALL_TOKENS[new_token]["tracker"].state == "unknown"
    # Same person: the new token resolves to the record's existing member_id.
    assert main.CALL_TOKENS[new_token]["member_id"] == "mid-red"

    rejoined = client.post(
        f"/call/rooms/{room_id}/join",
        headers={"Authorization": f"Bearer {new_token}"},
    )

    assert rejoined.status_code == 200
    members = rejoined.json()["members"]
    entries = [m for m in members if m["member_id"] == "mid-red"]
    assert len(entries) == 1
    assert entries[0]["state"] == "offline"
