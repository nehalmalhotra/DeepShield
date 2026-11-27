import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import api.main as main
import rooms
from _helpers import drive_to_red, drive_to_yellow


@pytest.fixture(autouse=True)
def debug_metrics(monkeypatch):
    """These tests drive the state machine with debug_score, which is only
    honoured with DEBUG_METRICS=1 set explicitly."""
    monkeypatch.setenv("DEBUG_METRICS", "1")


class _closing:
    """Enter a websocket context and tolerate the server having closed it
    first (RED revocation closes the socket from the server side)."""

    def __init__(self, websocket):
        self._websocket = websocket

    def __enter__(self):
        return self._websocket.__enter__()

    def __exit__(self, *exc_info):
        try:
            self._websocket.__exit__(None, None, None)
        except Exception:
            pass
        return False


def _call_token():
    token = "monitor-test-token"
    main.CALL_TOKENS[token] = {
        "phone": "9876543210", "member_id": "mid-monitor", "created": main.time.time(),
    }
    return token


def test_monitor_websocket_challenges_and_uses_debug_scores(monkeypatch):
    monkeypatch.setattr(main, "CHALLENGE_TIMEOUT_SECONDS", 20.0)
    client = TestClient(main.app)

    websocket = client.websocket_connect(f"/call/monitor?token={_call_token()}")
    with _closing(websocket) as websocket:
        # Opening status for a fresh call session.
        assert websocket.receive_json() == {
            "type": "status", "state": "green", "score": None, "signals": None,
        }

        # An undecodable frame is "no face": no state change on its own.
        websocket.send_json({"type": "frame", "frame": ""})
        assert websocket.receive_json()["state"] == "green"

        # Smoothing: TRIGGER_COUNT doubtful frames before yellow.
        drive_to_yellow(websocket)

        websocket.send_json({"type": "challenge_response", "passed": True})
        assert websocket.receive_json()["state"] == "green"

        # RED is terminal: the status arrives, then the socket is closed
        # (4403) and the call token is revoked -- see test_red_revokes_token.
        drive_to_red(websocket)


def test_monitor_websocket_rejects_invalid_call_token():
    client = TestClient(main.app)

    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect("/call/monitor?token=invalid") as websocket:
            # Accepted first, then closed: a browser only sees the code and
            # reason of a close that follows the handshake.
            websocket.receive_json()

    assert exc_info.value.code == 4401
    assert exc_info.value.reason == "session_expired"


def test_monitor_broadcasts_room_snapshot_state_changes_and_disconnect():
    rooms.ROOMS.clear()
    rooms._MEMBER_ROOMS.clear()
    room_id = rooms.create_room()
    rooms.join_room(room_id, "mid-a", "9876543210", "Alice")
    rooms.join_room(room_id, "mid-b", "9123456780", "Bob")
    main.CALL_TOKENS.clear()
    main.CALL_TOKENS["token-a"] = {
        "phone": "9876543210", "member_id": "mid-a", "name": "Alice", "room_id": room_id,
        "created": main.time.time(),
    }
    main.CALL_TOKENS["token-b"] = {
        "phone": "9123456780", "member_id": "mid-b", "name": "Bob", "room_id": room_id,
        "created": main.time.time(),
    }
    client = TestClient(main.app)

    websocket_a = client.websocket_connect("/call/monitor?token=token-a")
    websocket_a.__enter__()
    websocket_b = client.websocket_connect("/call/monitor?token=token-b")
    websocket_b.__enter__()

    try:
        snapshot_a = websocket_a.receive_json()
        snapshot_b = websocket_b.receive_json()
        assert snapshot_a["type"] == "room_snapshot"
        assert any(member["name"] == "Bob" for member in snapshot_a["members"])
        assert snapshot_b["type"] == "room_snapshot"

        # Each socket's own opening status follows its room snapshot.
        assert websocket_a.receive_json()["type"] == "status"
        assert websocket_b.receive_json()["type"] == "status"

        # B receives the green presence update emitted when B connects.
        assert websocket_a.receive_json() == {
            "type": "member_update",
            "member_id": "mid-b",
            "name": "Bob",
            "phone_masked": "******6780",
            "state": "green",
            "flag": None,
        }

        drive_to_yellow(websocket_a)
        assert websocket_b.receive_json() == {
            "type": "member_update",
            "member_id": "mid-a",
            "name": "Alice",
            "phone_masked": "******3210",
            "state": "yellow",
            "flag": None,
        }

        websocket_a.__exit__(None, None, None)
        assert websocket_b.receive_json() == {
            "type": "member_update",
            "member_id": "mid-a",
            "name": "Alice",
            "phone_masked": "******3210",
            "state": "offline",
            "flag": None,
        }
    finally:
        try:
            websocket_a.__exit__(None, None, None)
        except Exception:
            pass
        websocket_b.__exit__(None, None, None)
