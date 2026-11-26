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
import escalation
from _helpers import drive_to_yellow

# Written against the regular (facial-action) challenge path.
pytestmark = pytest.mark.usefixtures("regular_challenges")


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
    drive_to_yellow(websocket)


def _score_to_yellow(websocket, monkeypatch):
    """Gate off: patch the real scorer to a doubtful score and send enough
    plain frames to trip the window."""
    monkeypatch.setattr(
        main.ml_signals, "score_frame",
        lambda frame, baseline=None: {"score": 0.7, "signals": None},
    )
    for i in range(escalation.TRIGGER_COUNT):
        websocket.send_json({"type": "frame", "frame": ""})
        state = websocket.receive_json()["state"]
    assert state == "yellow"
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
        _score_to_yellow(websocket, monkeypatch)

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
        _score_to_yellow(websocket, monkeypatch)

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


def test_debug_gate_is_off_in_development_when_debug_metrics_is_unset(monkeypatch):
    """Off by default everywhere: APP_ENV=development no longer turns it on."""
    monkeypatch.delenv("DEBUG_METRICS", raising=False)
    monkeypatch.setenv("APP_ENV", "development")
    assert main._debug_metrics_enabled() is False


@pytest.mark.parametrize("value", ["0", "", "true", "yes", "on", "TRUE"])
def test_only_the_exact_value_1_turns_the_debug_gate_on(monkeypatch, value):
    monkeypatch.setenv("DEBUG_METRICS", value)
    assert main._debug_metrics_enabled() is False


def test_debug_score_is_ignored_when_the_gate_is_off(client, monkeypatch):
    """With the gate off a slider value of 0.0 is just a frame: here an
    undecodable one, i.e. "no face", which changes nothing within the
    no-face grace period."""
    monkeypatch.delenv("DEBUG_METRICS", raising=False)
    token = _call_token()

    with client.websocket_connect(f"/call/monitor?token={token}") as websocket:
        assert websocket.receive_json()["state"] == "green"
        for _ in range(escalation.WINDOW_SIZE * 2):
            websocket.send_json({"type": "frame", "frame": "", "debug_score": 0.0})
            status = websocket.receive_json()
            assert status["state"] == "green"
            assert status["score"] is None
            assert status["signals"]["reason"] == "bad_frame"

    assert main.CALL_TOKENS[token]["revoked"] is False


def test_passed_is_ignored_when_debug_metrics_is_unset(client, monkeypatch):
    monkeypatch.delenv("DEBUG_METRICS", raising=False)
    token = _call_token()

    websocket = client.websocket_connect(f"/call/monitor?token={token}")
    websocket.__enter__()
    try:
        assert websocket.receive_json()["state"] == "green"
        _score_to_yellow(websocket, monkeypatch)
        websocket.send_json({"type": "challenge_response", "passed": True})
        assert websocket.receive_json()["state"] == "red"
    finally:
        try:
            websocket.__exit__(None, None, None)
        except Exception:
            pass

    assert main.CALL_TOKENS[token]["revoked"] is True


def test_debug_gate_is_off_in_production_even_without_debug_metrics(monkeypatch):
    monkeypatch.delenv("DEBUG_METRICS", raising=False)
    monkeypatch.setenv("APP_ENV", "production")

    assert main._debug_metrics_enabled() is False


def test_env_example_ships_with_the_debug_gate_off():
    """Copying .env.example to .env must not switch the debug overrides on."""
    from pathlib import Path

    example = Path(main.__file__).resolve().parents[1] / ".env.example"
    values = dict(
        line.split("=", 1) for line in example.read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#") and "=" in line
    )
    assert values["DEBUG_METRICS"] == "0"
