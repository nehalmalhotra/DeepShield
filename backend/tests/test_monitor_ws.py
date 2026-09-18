import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import api.main as main


def _call_token():
    token = "monitor-test-token"
    main.CALL_TOKENS[token] = {"phone": "9876543210", "created": main.time.time()}
    return token


def test_monitor_websocket_challenges_and_uses_debug_scores(monkeypatch):
    monkeypatch.setattr(main, "CHALLENGE_INTERVAL_SECONDS", 120.0)
    monkeypatch.setattr(main, "CHALLENGE_TIMEOUT_SECONDS", 20.0)
    client = TestClient(main.app)

    with client.websocket_connect(f"/call/monitor?token={_call_token()}") as websocket:
        websocket.send_json({"type": "frame", "frame": ""})
        assert websocket.receive_json()["state"] == "green"

        websocket.send_json({"type": "frame", "frame": "", "debug_score": 0.7})
        assert websocket.receive_json()["state"] == "yellow"
        assert websocket.receive_json()["type"] == "challenge"

        websocket.send_json({"type": "challenge_response", "passed": True})
        assert websocket.receive_json()["state"] == "green"

        websocket.send_json({"type": "frame", "frame": "", "debug_score": 0.3})
        assert websocket.receive_json()["state"] == "red"


def test_monitor_websocket_rejects_invalid_call_token():
    client = TestClient(main.app)

    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect("/call/monitor?token=invalid"):
            pass

    assert exc_info.value.code == 4401
