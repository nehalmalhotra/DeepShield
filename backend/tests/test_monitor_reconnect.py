"""Escalation state belongs to the call token, not to the monitor socket.

Reconnecting with the same call token resumes the state the call was left
in, the challenge that was still pending, and that challenge's deadline --
including the case where the deadline lapsed while the socket was gone,
which resolves as a failed challenge.
"""
import pytest
from fastapi.testclient import TestClient

import api.main as main
from test_support import VALID_JPEG_DATA_URL


@pytest.fixture(autouse=True)
def clear_tokens():
    main.CALL_TOKENS.clear()
    yield
    main.CALL_TOKENS.clear()


@pytest.fixture()
def client():
    return TestClient(main.app)


def _call_token(token="reconnect-test-token"):
    main.CALL_TOKENS[token] = {
        "phone": "9876543210",
        "member_id": "mid-reconnect",
        "name": "Alice",
        "room_id": None,
        "created": main.time.time(),
        "tracker": main.EscalationTracker(),
        "challenge_prompt": None,
        "challenge_started_at": None,
    }
    main.CALL_TOKENS[token]["tracker"].last_challenge_at = main.time.time()
    return token


def test_reconnect_resumes_yellow_with_the_same_pending_challenge(client, monkeypatch):
    monkeypatch.setattr(main, "CHALLENGE_INTERVAL_SECONDS", 120.0)
    monkeypatch.setattr(main, "CHALLENGE_TIMEOUT_SECONDS", 20.0)
    token = _call_token()

    with client.websocket_connect(f"/call/monitor?token={token}") as websocket:
        assert websocket.receive_json()["state"] == "green"

        websocket.send_json({"type": "frame", "frame": VALID_JPEG_DATA_URL, "debug_score": 0.7})
        assert websocket.receive_json()["state"] == "yellow"
        challenge = websocket.receive_json()
        assert challenge["type"] == "challenge"

    with client.websocket_connect(f"/call/monitor?token={token}") as websocket:
        assert websocket.receive_json() == {
            "type": "status", "state": "yellow", "score": None, "signals": None,
        }
        reissued = websocket.receive_json()
        # Same challenge, same prompt; only the countdown has moved.
        assert {k: v for k, v in reissued.items() if k != "remaining_seconds"} ==                {k: v for k, v in challenge.items() if k != "remaining_seconds"}

    assert main.CALL_TOKENS[token]["tracker"].challenge_pending is True


def test_challenge_deadline_lapsing_while_disconnected_resolves_red(client, monkeypatch):
    monkeypatch.setattr(main, "CHALLENGE_INTERVAL_SECONDS", 120.0)
    monkeypatch.setattr(main, "CHALLENGE_TIMEOUT_SECONDS", 20.0)
    token = _call_token()

    with client.websocket_connect(f"/call/monitor?token={token}") as websocket:
        assert websocket.receive_json()["state"] == "green"

        websocket.send_json({"type": "frame", "frame": VALID_JPEG_DATA_URL, "debug_score": 0.7})
        assert websocket.receive_json()["state"] == "yellow"
        assert websocket.receive_json()["type"] == "challenge"

    # Disconnected past the challenge deadline.
    real_time = main.time.time
    monkeypatch.setattr(
        main.time, "time", lambda: real_time() + main.CHALLENGE_TIMEOUT_SECONDS + 1,
    )

    websocket = client.websocket_connect(f"/call/monitor?token={token}")
    websocket.__enter__()
    try:
        assert websocket.receive_json() == {
            "type": "status", "state": "red", "score": None, "signals": None,
        }
    finally:
        try:
            websocket.__exit__(None, None, None)
        except Exception:
            pass

    assert main.CALL_TOKENS[token]["challenge_prompt"] is None
