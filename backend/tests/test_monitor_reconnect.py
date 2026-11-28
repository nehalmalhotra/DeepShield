"""Escalation state belongs to the call token, not to the monitor socket.

Reconnecting with the same call token resumes the state the call was left
in, the challenge that was still pending, and that challenge's deadline --
including the case where the deadline lapsed while the socket was gone,
which resolves as a failed challenge.
"""
import pytest
from fastapi.testclient import TestClient

import api.main as main
import rooms


@pytest.fixture(autouse=True)
def clear_tokens():
    main.CALL_TOKENS.clear()
    rooms.ROOMS.clear()
    rooms._MEMBER_ROOMS.clear()
    yield
    main.CALL_TOKENS.clear()
    rooms.ROOMS.clear()
    rooms._MEMBER_ROOMS.clear()


@pytest.fixture()
def client():
    return TestClient(main.app)


@pytest.fixture(autouse=True)
def choose_facial_challenge(monkeypatch):
    monkeypatch.setattr(
        main, "_select_live_challenge_prompt", lambda _session: "blink_smile",
    )


def _call_token(token="reconnect-test-token"):
    room_id = rooms.create_room()
    rooms.join_room(room_id, "mid-reconnect", "9876543210", "Alice")
    main.CALL_TOKENS[token] = {
        "phone": "9876543210",
        "member_id": "mid-reconnect",
        "name": "Alice",
        "room_id": room_id,
        "created": main.time.time(),
        "tracker": main.EscalationTracker(),
        "challenge_prompt": None,
        "challenge_started_at": None,
        "next_challenge_at": main.time.time(),
        "last_liveness_challenge_status": "passed",
        "revoked": False,
    }
    return token


def test_reconnect_resumes_the_same_pending_challenge_without_detector_state(client, monkeypatch):
    monkeypatch.setattr(main, "CHALLENGE_INTERVAL_SECONDS", 120.0)
    monkeypatch.setattr(main, "CHALLENGE_TIMEOUT_SECONDS", 20.0)
    token = _call_token()

    with client.websocket_connect(f"/call/monitor?token={token}") as websocket:
        websocket.receive_json()
        websocket.receive_json()
        assert websocket.receive_json()["state"] == "unknown"
        challenge = websocket.receive_json()
        assert challenge["type"] == "challenge"

    with client.websocket_connect(f"/call/monitor?token={token}") as websocket:
        websocket.receive_json()
        websocket.receive_json()
        opening = websocket.receive_json()
        assert opening["state"] == "unknown"
        assert opening["liveness_status"] == "pending"
        reissued = websocket.receive_json()
        # Same challenge, same prompt; only the countdown has moved.
        assert {k: v for k, v in reissued.items() if k != "remaining_seconds"} ==                {k: v for k, v in challenge.items() if k != "remaining_seconds"}

    assert main.CALL_TOKENS[token]["challenge_prompt"] is not None


def test_challenge_deadline_lapsing_while_disconnected_revokes_liveness_session(client, monkeypatch):
    monkeypatch.setattr(main, "CHALLENGE_INTERVAL_SECONDS", 120.0)
    monkeypatch.setattr(main, "CHALLENGE_TIMEOUT_SECONDS", 20.0)
    token = _call_token()

    with client.websocket_connect(f"/call/monitor?token={token}") as websocket:
        websocket.receive_json()
        websocket.receive_json()
        assert websocket.receive_json()["state"] == "unknown"
        assert websocket.receive_json()["type"] == "challenge"

    # Disconnected past the challenge deadline.
    real_time = main.time.time
    monkeypatch.setattr(
        main.time, "time", lambda: real_time() + main.CHALLENGE_TIMEOUT_SECONDS + 1,
    )

    websocket = client.websocket_connect(f"/call/monitor?token={token}")
    websocket.__enter__()
    try:
        websocket.receive_json()  # room_snapshot
        websocket.receive_json()  # monitoring_snapshot
        status = websocket.receive_json()
        assert status["state"] == "unknown"
        assert status["liveness_status"] == "failed"
    finally:
        try:
            websocket.__exit__(None, None, None)
        except Exception:
            pass

    assert main.CALL_TOKENS[token]["challenge_prompt"] is None
    assert main.CALL_TOKENS[token]["revoked"] is True
