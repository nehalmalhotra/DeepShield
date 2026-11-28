import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import api.main as main
import rooms
import sessions


@pytest.fixture(autouse=True)
def clear_state():
    rooms.ROOMS.clear()
    rooms._MEMBER_ROOMS.clear()
    main.CALL_TOKENS.clear()
    yield
    rooms.ROOMS.clear()
    rooms._MEMBER_ROOMS.clear()
    main.CALL_TOKENS.clear()


def _call_record(member_id, phone, name, room_id=None):
    return {
        "phone": phone,
        "member_id": member_id,
        "name": name,
        "identity_verification_status": "verified",
        "gaze_verification_status": "passed",
        "room_id": room_id,
        "created": main.time.time(),
        "tracker": main.EscalationTracker(),
        "challenge_prompt": None,
        "challenge_started_at": None,
        "next_challenge_at": main.time.time() + 120.0,
        "last_liveness_challenge_status": "passed",
        "revoked": False,
    }


def _call_token(token="monitor-test-token", room=False):
    member_id = "mid-monitor"
    room_id = None
    if room:
        room_id = rooms.create_room()
        rooms.join_room(
            room_id,
            member_id,
            "9876543210",
            "Alice",
            identity_verification_status="verified",
            gaze_verification_status="passed",
        )
    main.CALL_TOKENS[token] = _call_record(
        member_id,
        "9876543210",
        "Alice",
        room_id,
    )
    return token


def test_client_frames_are_rejected_without_decoding_or_analysis(monkeypatch):
    token = _call_token()
    client = TestClient(main.app)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("client frames must not enter monitoring")

    monkeypatch.setattr(main, "_decode_frame", forbidden)
    monkeypatch.setattr(sessions, "process_live_behavioral_frame", forbidden)
    monkeypatch.setattr(main.ml_signals, "score_frame", forbidden)

    with client.websocket_connect(f"/call/monitor?token={token}") as websocket:
        opening = websocket.receive_json()
        assert opening["state"] == "unknown"
        assert opening["score"] is None
        assert opening["visual_deepfake_detection_status"] == "not_implemented"

        websocket.send_json({
            "type": "frame",
            "frame": "invalid and untrusted",
            "debug_score": 0.1,
            "frame_id": "forged",
        })
        assert websocket.receive_json() == {
            "type": "error",
            "detail": "client_frames_not_authoritative",
        }

    assert main.CALL_TOKENS[token]["tracker"].state == "unknown"
    assert "last_score" not in main.CALL_TOKENS[token]


def test_challenge_is_scheduled_by_room_interval_not_detector_score(monkeypatch):
    monkeypatch.setattr(
        main, "_select_live_challenge_prompt", lambda _session: "blink_smile",
    )
    token = _call_token(room=True)
    main.CALL_TOKENS[token]["next_challenge_at"] = main.time.time()
    client = TestClient(main.app)

    with client.websocket_connect(f"/call/monitor?token={token}") as websocket:
        assert websocket.receive_json()["type"] == "room_snapshot"
        assert websocket.receive_json()["type"] == "monitoring_snapshot"
        opening = websocket.receive_json()
        assert opening["state"] == "unknown"
        challenge = websocket.receive_json()
        assert challenge["type"] == "challenge"
        assert challenge["prompt"] == "blink_smile"


def test_monitor_websocket_rejects_invalid_call_token():
    client = TestClient(main.app)

    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect("/call/monitor?token=invalid"):
            pass

    assert exc_info.value.code == 4401


def test_monitor_broadcasts_room_snapshot_monitoring_and_disconnect():
    room_id = rooms.create_room()
    rooms.join_room(
        room_id, "mid-a", "9876543210", "Alice",
        identity_verification_status="verified",
        gaze_verification_status="passed",
    )
    rooms.join_room(
        room_id, "mid-b", "9123456780", "Bob",
        identity_verification_status="verified",
        gaze_verification_status="passed",
    )
    main.CALL_TOKENS["token-a"] = _call_record(
        "mid-a", "9876543210", "Alice", room_id,
    )
    main.CALL_TOKENS["token-b"] = _call_record(
        "mid-b", "9123456780", "Bob", room_id,
    )
    client = TestClient(main.app)

    websocket_a = client.websocket_connect("/call/monitor?token=token-a")
    websocket_a.__enter__()
    websocket_b = client.websocket_connect("/call/monitor?token=token-b")
    websocket_b.__enter__()
    try:
        assert websocket_a.receive_json()["type"] == "room_snapshot"
        assert websocket_a.receive_json()["type"] == "monitoring_snapshot"
        assert websocket_a.receive_json()["type"] == "status"

        snapshot_b = websocket_b.receive_json()
        assert snapshot_b["type"] == "room_snapshot"
        assert any(member["name"] == "Alice" for member in snapshot_b["members"])
        assert websocket_b.receive_json()["type"] == "monitoring_snapshot"
        assert websocket_b.receive_json()["type"] == "status"

        joined = websocket_a.receive_json()
        assert joined == {
            "type": "member_update",
            "member_id": "mid-b",
            "name": "Bob",
            "phone_masked": "******6780",
            "identity_verification_status": "verified",
            "gaze_verification_status": "passed",
            "state": "unknown",
        }

        websocket_a.send_json({"type": "frame", "frame": "ignored"})
        assert websocket_a.receive_json()["detail"] == "client_frames_not_authoritative"

        websocket_a.__exit__(None, None, None)
        assert websocket_b.receive_json() == {
            "type": "member_update",
            "member_id": "mid-a",
            "name": "Alice",
            "phone_masked": "******3210",
            "identity_verification_status": "verified",
            "gaze_verification_status": "passed",
            "state": "offline",
        }
    finally:
        try:
            websocket_a.__exit__(None, None, None)
        except Exception:
            pass
        websocket_b.__exit__(None, None, None)
