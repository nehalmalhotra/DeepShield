"""A client never decides whether it passed its own liveness challenge.

`challenge_response.passed` is honoured only behind the debug gate. In normal
operation the frames decide, and an empty response fails liveness without
changing the unavailable visual-detector state.
"""
import logging

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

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


def _call_token(token="trust-test-token"):
    tracker = main.EscalationTracker()
    room_id = rooms.create_room()
    rooms.join_room(room_id, "mid-trust", "9876543210", "Alice")
    main.CALL_TOKENS[token] = {
        "phone": "9876543210",
        "member_id": "mid-trust",
        "name": "Alice",
        "room_id": room_id,
        "created": main.time.time(),
        "tracker": tracker,
        "challenge_prompt": None,
        "challenge_started_at": None,
        "next_challenge_at": main.time.time(),
        "revoked": False,
    }
    return token


def _drive_to_challenge(websocket):
    """The configured interval schedules a challenge while detector state stays unknown."""
    assert websocket.receive_json()["type"] == "room_snapshot"
    assert websocket.receive_json()["type"] == "monitoring_snapshot"
    assert websocket.receive_json()["state"] == "unknown"
    assert websocket.receive_json()["type"] == "challenge"


def test_passed_is_ignored_when_the_debug_gate_is_off(client, monkeypatch):
    monkeypatch.setenv("DEBUG_METRICS", "0")
    token = _call_token()

    websocket = client.websocket_connect(f"/call/monitor?token={token}")
    websocket.__enter__()
    try:
        _drive_to_challenge(websocket)

        # The lie: passed=true with nothing to back it up.
        websocket.send_json({"type": "challenge_response", "passed": True})

        failure = websocket.receive_json()
        assert failure["state"] == "unknown"
        assert failure["liveness_status"] == "failed"
        with pytest.raises(WebSocketDisconnect) as exc_info:
            websocket.receive_json()
        assert exc_info.value.code == 4403
    finally:
        try:
            websocket.__exit__(None, None, None)
        except Exception:
            pass

    assert main.CALL_TOKENS[token]["revoked"] is True


def test_empty_frames_fail_when_the_debug_gate_is_off(client, monkeypatch):
    monkeypatch.setenv("DEBUG_METRICS", "0")
    token = _call_token()

    websocket = client.websocket_connect(f"/call/monitor?token={token}")
    websocket.__enter__()
    try:
        _drive_to_challenge(websocket)

        websocket.send_json({"type": "challenge_response", "frames": []})

        failure = websocket.receive_json()
        assert failure["state"] == "unknown"
        assert failure["liveness_status"] == "failed"
        with pytest.raises(WebSocketDisconnect) as exc_info:
            websocket.receive_json()
        assert exc_info.value.code == 4403
    finally:
        try:
            websocket.__exit__(None, None, None)
        except Exception:
            pass


def test_passed_is_honoured_when_the_debug_gate_is_on(client, monkeypatch, caplog):
    monkeypatch.setenv("DEBUG_METRICS", "1")
    token = _call_token()

    with caplog.at_level(logging.WARNING, logger="deepshield"):
        with client.websocket_connect(f"/call/monitor?token={token}") as websocket:
            _drive_to_challenge(websocket)
            websocket.send_json({"type": "challenge_response", "passed": True})
            status = websocket.receive_json()
            assert status["state"] == "unknown"
            assert status["liveness_status"] == "passed"

    assert main.CALL_TOKENS[token]["revoked"] is False
    assert "challenge_response.passed honoured (debug)" in caplog.text


def test_debug_gate_follows_app_env_when_debug_metrics_is_unset(client, monkeypatch):
    """DEBUG_METRICS unset + APP_ENV=development is the gate-on case."""
    monkeypatch.delenv("DEBUG_METRICS", raising=False)
    monkeypatch.setenv("APP_ENV", "development")
    assert main._debug_metrics_enabled() is True
    token = _call_token()

    with client.websocket_connect(f"/call/monitor?token={token}") as websocket:
        _drive_to_challenge(websocket)
        websocket.send_json({"type": "challenge_response", "passed": True})
        status = websocket.receive_json()
        assert status["state"] == "unknown"
        assert status["liveness_status"] == "passed"


def test_debug_gate_is_off_in_production_even_without_debug_metrics(monkeypatch):
    monkeypatch.delenv("DEBUG_METRICS", raising=False)
    monkeypatch.setenv("APP_ENV", "production")

    assert main._debug_metrics_enabled() is False
