"""A client never decides whether it passed its own liveness challenge.

`challenge_response.passed` is honoured only behind the same debug gate as
`debug_score`. With the gate off the field is ignored outright, the frames
decide, and a response with no frames fails — which from yellow means red,
which revokes the call token and closes the socket 4403.
"""
import logging

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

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


def _call_token(token="trust-test-token"):
    tracker = main.EscalationTracker()
    tracker.last_challenge_at = main.time.time()
    main.CALL_TOKENS[token] = {
        "phone": "9876543210",
        "member_id": "mid-trust",
        "name": "Alice",
        "room_id": None,
        "created": main.time.time(),
        "tracker": tracker,
        "challenge_prompt": None,
        "challenge_started_at": None,
        "revoked": False,
    }
    return token


def _drive_to_challenge(websocket):
    """Green -> yellow, so a challenge is outstanding."""
    assert websocket.receive_json()["state"] == "green"
    websocket.send_json({"type": "frame", "frame": VALID_JPEG_DATA_URL, "debug_score": 0.7})
    assert websocket.receive_json()["state"] == "yellow"
    assert websocket.receive_json()["type"] == "challenge"


def test_passed_is_ignored_when_the_debug_gate_is_off(client, monkeypatch):
    monkeypatch.setenv("DEBUG_METRICS", "0")
    token = _call_token()

    websocket = client.websocket_connect(f"/call/monitor?token={token}")
    websocket.__enter__()
    try:
        # debug_score is gated too, so drive to yellow with a real score by
        # patching the scorer rather than asking the server to trust us.
        assert websocket.receive_json()["state"] == "green"
        monkeypatch.setattr(
            main.ml_signals, "score_frame",
            lambda frame, baseline=None: {"score": 0.7, "signals": None},
        )
        websocket.send_json({"type": "frame", "frame": VALID_JPEG_DATA_URL})
        assert websocket.receive_json()["state"] == "yellow"
        assert websocket.receive_json()["type"] == "challenge"

        # The lie: passed=true with nothing to back it up.
        websocket.send_json({"type": "challenge_response", "passed": True})

        assert websocket.receive_json()["state"] == "red"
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
        assert websocket.receive_json()["state"] == "green"
        monkeypatch.setattr(
            main.ml_signals, "score_frame",
            lambda frame, baseline=None: {"score": 0.7, "signals": None},
        )
        websocket.send_json({"type": "frame", "frame": VALID_JPEG_DATA_URL})
        assert websocket.receive_json()["state"] == "yellow"
        assert websocket.receive_json()["type"] == "challenge"

        websocket.send_json({"type": "challenge_response", "frames": []})

        assert websocket.receive_json()["state"] == "red"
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
            assert websocket.receive_json()["state"] == "green"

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
        assert websocket.receive_json()["state"] == "green"


def test_debug_gate_is_off_in_production_even_without_debug_metrics(monkeypatch):
    monkeypatch.delenv("DEBUG_METRICS", raising=False)
    monkeypatch.setenv("APP_ENV", "production")

    assert main._debug_metrics_enabled() is False
