"""/call/monitor with the real score_frame (dlib encoder mocked).

Covers: the call's baseline reaches the scorer; scoring runs in the
threadpool, never on the event loop; frames that arrive while one is being
scored replace each other (older dropped, nothing queued); smoothing and the
no-face rule end to end; and no challenge is ever raised while green.
"""
import asyncio
import threading

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import api.main as main
import escalation
import ml_signals
from _helpers import BASELINE, FRAME, encoding_at_distance, patch_encoder

# Written against the regular (facial-action) challenge path.
pytestmark = pytest.mark.usefixtures("regular_challenges")

TOKEN = "scoring-test-token"


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.delenv("DEBUG_METRICS", raising=False)
    main.CALL_TOKENS.clear()
    yield
    main.CALL_TOKENS.clear()


@pytest.fixture()
def client():
    return TestClient(main.app)


def _call_token(baseline=BASELINE):
    main.CALL_TOKENS[TOKEN] = {
        "phone": "9444400041", "member_id": "mid-scoring", "name": "Dana",
        "room_id": None, "created": main.time.time(),
        "baseline": baseline,
        "tracker": main.EscalationTracker(),
        "challenge_prompt": None, "challenge_started_at": None, "revoked": False,
    }
    return TOKEN


class _Socket:
    """websocket_connect that tolerates a server-side close on exit."""

    def __init__(self, client, token):
        self._ws = client.websocket_connect(f"/call/monitor?token={token}")

    def __enter__(self):
        ws = self._ws.__enter__()
        assert ws.receive_json()["type"] == "status"  # opening status
        return ws

    def __exit__(self, *exc):
        try:
            self._ws.__exit__(None, None, None)
        except Exception:
            pass
        return False


def _frame(ws):
    ws.send_json({"type": "frame", "frame": FRAME})
    status = ws.receive_json()
    assert status["type"] == "status", status
    return status


# ── Item 1: real score, baseline passed in ──────────────────────────────────

def test_the_call_baseline_reaches_score_frame(client, monkeypatch):
    seen = []
    real = ml_signals.score_frame

    def spy(frame, baseline=None):
        seen.append(baseline)
        return real(frame, baseline)

    monkeypatch.setattr(ml_signals, "score_frame", spy)
    patch_encoder(monkeypatch, encoding_at_distance(0.2))
    with _Socket(client, _call_token()) as ws:
        status = _frame(ws)

    assert seen == [BASELINE]
    assert status["state"] == "green"
    assert status["score"] == ml_signals.distance_to_score(0.2)
    assert status["signals"]["reason"] == "match"
    assert status["signals"]["face_distance"] == pytest.approx(0.2)


def test_a_noise_frame_is_no_longer_green_with_a_score(client, monkeypatch):
    """The audit's probe: a face-less frame used to score a constant 0.95."""
    patch_encoder(monkeypatch, face_count=0)
    with _Socket(client, _call_token()) as ws:
        status = _frame(ws)
    assert status["score"] is None
    assert status["signals"]["reason"] == "no_face"


def test_a_token_without_a_baseline_fails_closed(client, monkeypatch):
    patch_encoder(monkeypatch)
    with _Socket(client, _call_token(baseline=None)) as ws:
        states = [_frame(ws)["state"] for _ in range(escalation.TRIGGER_COUNT)]
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
    assert states == ["green"] * (escalation.TRIGGER_COUNT - 1) + ["red"]
    assert exc.value.code == 4403


# ── Item 3: smoothing end to end ────────────────────────────────────────────

def test_one_mismatching_frame_does_not_move_the_badge(client, monkeypatch):
    patch_encoder(monkeypatch, encoding_at_distance(0.2))
    with _Socket(client, _call_token()) as ws:
        _frame(ws)
        patch_encoder(monkeypatch, encoding_at_distance(0.9))
        assert _frame(ws)["state"] == "green"
        patch_encoder(monkeypatch, encoding_at_distance(0.2))
        assert _frame(ws)["state"] == "green"
    assert main.CALL_TOKENS[TOKEN]["revoked"] is False


def test_someone_else_in_the_seat_goes_red_after_the_window(client, monkeypatch):
    patch_encoder(monkeypatch, encoding_at_distance(0.85))
    with _Socket(client, _call_token()) as ws:
        states = [_frame(ws)["state"] for _ in range(escalation.TRIGGER_COUNT)]
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
    assert states == ["green"] * (escalation.TRIGGER_COUNT - 1) + ["red"]
    assert exc.value.code == 4403
    assert main.CALL_TOKENS[TOKEN]["revoked"] is True


def test_no_face_goes_yellow_with_a_challenge_never_red(client, monkeypatch):
    monkeypatch.setattr(escalation, "NO_FACE_YELLOW_SECONDS", 0.0)
    patch_encoder(monkeypatch, face_count=0)
    with _Socket(client, _call_token()) as ws:
        assert _frame(ws)["state"] == "yellow"
        assert ws.receive_json()["type"] == "challenge"
        for _ in range(escalation.WINDOW_SIZE * 2):
            assert _frame(ws)["state"] == "yellow"
    assert main.CALL_TOKENS[TOKEN]["revoked"] is False


def test_coming_back_and_passing_the_challenge_returns_green(client, monkeypatch):
    monkeypatch.setattr(escalation, "NO_FACE_YELLOW_SECONDS", 0.0)
    monkeypatch.setattr(main, "_evaluate_challenge",
                        lambda prompt, frames, baseline, user_id=None: main.CHALLENGE_PASSED)
    patch_encoder(monkeypatch, face_count=0)
    with _Socket(client, _call_token()) as ws:
        assert _frame(ws)["state"] == "yellow"
        assert ws.receive_json()["type"] == "challenge"
        patch_encoder(monkeypatch, encoding_at_distance(0.2))
        assert _frame(ws)["state"] == "yellow"  # yellow waits for the challenge
        ws.send_json({"type": "challenge_response", "frames": [FRAME]})
        assert ws.receive_json()["state"] == "green"
        assert _frame(ws)["state"] == "green"


# ── Item 5: no periodic challenge ───────────────────────────────────────────

def test_the_periodic_challenge_setting_is_gone():
    assert not hasattr(main, "CHALLENGE_INTERVAL_SECONDS")


def test_green_never_raises_a_challenge_however_long_it_lasts(client, monkeypatch):
    patch_encoder(monkeypatch, encoding_at_distance(0.2))
    real_time = main.time.time
    with _Socket(client, _call_token()) as ws:
        # Ten minutes later, many frames on: still no challenge.
        monkeypatch.setattr(main.time, "time", lambda: real_time() + 600)
        for _ in range(escalation.WINDOW_SIZE * 3):
            assert _frame(ws)["state"] == "green"
        ws.send_json({"type": "nope"})
        # The next message is the error reply, not a challenge.
        assert ws.receive_json() == {"type": "error", "detail": "unknown_message_type"}


# ── Item 2: off the event loop, drop older frames ───────────────────────────

def test_scoring_runs_in_a_worker_thread_not_on_the_event_loop(client, monkeypatch):
    where = {}

    def spy(frame, baseline=None):
        try:
            asyncio.get_running_loop()
            where["loop"] = True
        except RuntimeError:
            where["loop"] = False
        where["thread"] = threading.current_thread().name
        return {"score": 0.95, "signals": {"reason": "match"}}

    monkeypatch.setattr(ml_signals, "score_frame", spy)
    with _Socket(client, _call_token()) as ws:
        _frame(ws)
    assert where["loop"] is False


def test_the_socket_stays_responsive_while_a_frame_is_being_scored(client, monkeypatch):
    started, release = threading.Event(), threading.Event()

    def slow(frame_data, baseline, debug_score=None):
        started.set()
        assert release.wait(10)
        return {"score": 0.95, "signals": {"reason": "match"}}

    monkeypatch.setattr(main, "_score_monitor_frame", slow)
    with _Socket(client, _call_token()) as ws:
        ws.send_json({"type": "frame", "frame": "f1"})
        assert started.wait(10)
        # dlib is "running"; the loop must still answer other messages.
        ws.send_json({"type": "nope"})
        assert ws.receive_json()["type"] == "error"
        release.set()
        assert ws.receive_json()["type"] == "status"


def test_frames_arriving_during_scoring_replace_each_other(client, monkeypatch):
    scored = []
    started, release = threading.Event(), threading.Event()

    def slow(frame_data, baseline, debug_score=None):
        scored.append(frame_data)
        if frame_data == "f1":
            started.set()
            assert release.wait(10)
        return {"score": 0.95, "signals": {"reason": "match"}}

    monkeypatch.setattr(main, "_score_monitor_frame", slow)
    with _Socket(client, _call_token()) as ws:
        ws.send_json({"type": "frame", "frame": "f1"})
        assert started.wait(10)
        for name in ("f2", "f3", "f4"):
            ws.send_json({"type": "frame", "frame": name})
        # Messages are read in order, so once this is answered f2..f4 have
        # all been through the pending slot.
        ws.send_json({"type": "nope"})
        assert ws.receive_json()["type"] == "error"
        release.set()
        assert ws.receive_json()["type"] == "status"  # f1
        assert ws.receive_json()["type"] == "status"  # f4
        ws.send_json({"type": "nope"})
        assert ws.receive_json()["type"] == "error"   # and nothing else

    assert scored == ["f1", "f4"]
    assert main.CALL_TOKENS[TOKEN]["frames_dropped"] == 2


def test_challenge_frames_are_evaluated_in_a_worker_thread(client, monkeypatch):
    where = {}

    def spy(prompt, frames, baseline, user_id=None):
        try:
            asyncio.get_running_loop()
            where["loop"] = True
        except RuntimeError:
            where["loop"] = False
        return main.CHALLENGE_PASSED

    monkeypatch.setattr(escalation, "NO_FACE_YELLOW_SECONDS", 0.0)
    monkeypatch.setattr(main, "_evaluate_challenge", spy)
    patch_encoder(monkeypatch, face_count=0)
    with _Socket(client, _call_token()) as ws:
        _frame(ws)
        assert ws.receive_json()["type"] == "challenge"
        ws.send_json({"type": "challenge_response", "frames": [FRAME]})
        assert ws.receive_json()["state"] == "green"
    assert where["loop"] is False


def test_challenge_times_out_even_if_the_client_goes_quiet(client, monkeypatch):
    """The deadline is enforced by the reader's poll, not by the next message."""
    monkeypatch.setattr(escalation, "NO_FACE_YELLOW_SECONDS", 0.0)
    monkeypatch.setattr(main, "CHALLENGE_TIMEOUT_SECONDS", 0.3)
    monkeypatch.setattr(main, "MONITOR_POLL_SECONDS", 0.05)
    patch_encoder(monkeypatch, face_count=0)
    with _Socket(client, _call_token()) as ws:
        _frame(ws)
        assert ws.receive_json()["type"] == "challenge"
        # Send nothing more.
        assert ws.receive_json()["state"] == "red"
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
    assert exc.value.code == 4403
