"""Frame watchdog: a monitor socket that receives no frame for
escalation.FRAME_WATCHDOG_SECONDS is treated exactly like no face -- green
goes yellow and the usual challenge is issued -- on the server's own timer.
"""
import time

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import api.main as main
import escalation
from escalation import EscalationTracker

WATCHDOG = 0.3


@pytest.fixture(autouse=True)
def fast_watchdog(monkeypatch):
    monkeypatch.setenv("DEBUG_METRICS", "1")
    monkeypatch.setattr(escalation, "FRAME_WATCHDOG_SECONDS", WATCHDOG)
    monkeypatch.setattr(main, "MONITOR_POLL_SECONDS", 0.05)
    monkeypatch.setattr(main, "CHALLENGE_TIMEOUT_SECONDS", 20.0)
    main.CALL_TOKENS.clear()
    yield
    main.CALL_TOKENS.clear()


@pytest.fixture()
def client():
    return TestClient(main.app)


def _token(name="watchdog-token", **extra):
    main.CALL_TOKENS[name] = {
        "phone": "9876543210", "member_id": "mid-watchdog", "created": time.time(),
        **extra,
    }
    return name


# ── Tracker ──────────────────────────────────────────────────────────────────

def test_frames_stalled_turns_green_yellow_with_a_challenge_owed():
    tracker = EscalationTracker(clock=lambda: 100.0)
    assert tracker.frames_stalled() == escalation.YELLOW
    assert tracker.challenge_pending is True
    assert len(tracker.yellow_episodes()) == 1


def test_frames_stalled_counts_toward_the_yellow_episode_cap():
    now = [0.0]
    tracker = EscalationTracker(clock=lambda: now[0])
    for _ in range(escalation.MAX_YELLOW_EPISODES):
        assert tracker.frames_stalled() == escalation.YELLOW
        tracker.challenge_response(True)
        now[0] += 1.0
    assert tracker.frames_stalled() == escalation.RED


def test_frames_stalled_changes_nothing_outside_green():
    tracker = EscalationTracker(clock=lambda: 0.0)
    tracker.frames_stalled()
    tracker.challenge_pending = False
    assert tracker.frames_stalled() == escalation.YELLOW
    assert tracker.challenge_pending is False
    tracker.state = escalation.RED
    assert tracker.frames_stalled() == escalation.RED


# ── Monitor socket ───────────────────────────────────────────────────────────

def test_silent_socket_goes_yellow_and_is_challenged(client):
    with client.websocket_connect(f"/call/monitor?token={_token()}") as ws:
        assert ws.receive_json()["state"] == "green"
        started = time.monotonic()
        status = ws.receive_json()
        elapsed = time.monotonic() - started
        assert status["type"] == "status"
        assert status["state"] == "yellow"
        assert status["score"] is None
        assert status["signals"]["reason"] == escalation.REASON_FRAME_TIMEOUT
        assert elapsed >= WATCHDOG * 0.8
        challenge = ws.receive_json()
        assert challenge["type"] == "challenge"
        assert challenge["reason"] == "yellow"


def test_frames_keep_the_watchdog_quiet(client):
    with client.websocket_connect(f"/call/monitor?token={_token()}") as ws:
        assert ws.receive_json()["state"] == "green"
        deadline = time.monotonic() + WATCHDOG * 4
        while time.monotonic() < deadline:
            ws.send_json({"type": "frame", "frame": "", "debug_score": 0.95})
            status = ws.receive_json()
            assert status["type"] == "status"
            assert status["state"] == "green", status
            time.sleep(WATCHDOG / 4)


def test_non_frame_messages_do_not_hold_the_watchdog_off(client):
    with client.websocket_connect(f"/call/monitor?token={_token()}") as ws:
        assert ws.receive_json()["state"] == "green"
        deadline = time.monotonic() + WATCHDOG * 6
        seen_yellow = False
        while time.monotonic() < deadline and not seen_yellow:
            ws.send_json({"type": "noise"})
            msg = ws.receive_json()
            if msg["type"] == "status":
                assert msg["state"] == "yellow"
                seen_yellow = True
            else:
                assert msg == {"type": "error", "detail": "unknown_message_type"}
            time.sleep(WATCHDOG / 6)
        assert seen_yellow


def test_reconnecting_does_not_reset_the_watchdog_clock(client):
    token = _token(last_frame_at=time.time() - 10)
    with client.websocket_connect(f"/call/monitor?token={token}") as ws:
        assert ws.receive_json()["state"] == "green"
        started = time.monotonic()
        status = ws.receive_json()
        assert status["state"] == "yellow"
        # Fires on the first pass, not a full window after the reconnect.
        assert time.monotonic() - started < WATCHDOG
        assert ws.receive_json()["type"] == "challenge"


def test_watchdog_past_the_episode_cap_goes_red_and_revokes(client):
    tracker = EscalationTracker()
    now = time.monotonic()
    tracker._yellow_entries = [now] * escalation.MAX_YELLOW_EPISODES
    token = _token(tracker=tracker)
    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect(f"/call/monitor?token={token}") as ws:
            assert ws.receive_json()["state"] == "green"
            status = ws.receive_json()
            assert status["state"] == "red"
            assert status["signals"]["reason"] == escalation.REASON_FRAME_TIMEOUT
            ws.receive_json()
    assert exc.value.code == 4403
    assert main.CALL_TOKENS[token]["revoked"] is True


def test_no_watchdog_while_yellow(client, monkeypatch):
    tracker = EscalationTracker()
    tracker.frames_stalled()          # yellow
    tracker.challenge_pending = False  # e.g. after a yellow_flag occlusion failure
    token = _token(tracker=tracker, last_frame_at=time.time() - 10)
    with client.websocket_connect(f"/call/monitor?token={token}") as ws:
        assert ws.receive_json()["state"] == "yellow"
        time.sleep(WATCHDOG * 3)
        ws.send_json({"type": "noise"})
        # The only reply is to the noise: no watchdog status, no challenge.
        assert ws.receive_json() == {"type": "error", "detail": "unknown_message_type"}


def test_a_passed_challenge_restarts_the_watchdog_window(client, regular_challenges):
    with client.websocket_connect(f"/call/monitor?token={_token()}") as ws:
        assert ws.receive_json()["state"] == "green"
        assert ws.receive_json()["state"] == "yellow"   # silent -> watchdog
        assert ws.receive_json()["type"] == "challenge"
        time.sleep(WATCHDOG * 2)
        ws.send_json({"type": "challenge_response", "passed": True})
        resolved = ws.receive_json()
        assert resolved["state"] == "green"
        assert resolved["detail"] == "debug_passed"
        # A full window before the next watchdog status, not an immediate one.
        started = time.monotonic()
        again = ws.receive_json()
        assert again["state"] == "yellow"
        assert time.monotonic() - started >= WATCHDOG * 0.8
