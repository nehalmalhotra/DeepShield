"""A challenge passes only if the action was performed AND the face in the
challenge frames matches the baseline, with the join thresholds.

No real faces: MediaPipe (extract_landmarks / validate_prompt) and the dlib
encoder are both mocked, so each test states what the frames "show".
"""
import itertools

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import api.main as main
import escalation
import ml_signals
from _helpers import BASELINE, FRAME, encoding_at_distance, patch_encoder

# Written against the regular (facial-action) challenge path.
pytestmark = pytest.mark.usefixtures("regular_challenges")

TOKEN = "challenge-face-token"
PROMPT = "blink_smile"


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.delenv("DEBUG_METRICS", raising=False)
    main.CALL_TOKENS.clear()
    yield
    main.CALL_TOKENS.clear()


def _action(monkeypatch, performed):
    """MediaPipe sees a face in every frame and says whether the prompt was
    performed."""
    monkeypatch.setattr(main.cv_engine, "extract_landmarks", lambda frame: object())
    monkeypatch.setattr(main.cv_engine, "validate_prompt",
                        lambda prompt, seq, timestamps=None: performed and bool(seq))


# ── _evaluate_challenge, directly ───────────────────────────────────────────

def test_action_and_matching_face_passes(monkeypatch):
    _action(monkeypatch, True)
    patch_encoder(monkeypatch, encoding_at_distance(0.3))
    assert main._evaluate_challenge(PROMPT, [FRAME] * 20, BASELINE) == main.CHALLENGE_PASSED


def test_action_by_someone_else_fails_face_mismatch(monkeypatch):
    _action(monkeypatch, True)
    patch_encoder(monkeypatch, encoding_at_distance(0.8))
    assert main._evaluate_challenge(PROMPT, [FRAME] * 20, BASELINE) == "face_mismatch"


def test_action_by_a_look_alike_fails(monkeypatch):
    """Distance 0.50-0.60: doubtful frames never count as a confident match,
    so the look-alike cannot pass the challenge that their doubt raised."""
    _action(monkeypatch, True)
    patch_encoder(monkeypatch, encoding_at_distance(0.55))
    assert main._evaluate_challenge(PROMPT, [FRAME] * 20, BASELINE) == "face_mismatch"


def test_matching_face_without_the_action_fails(monkeypatch):
    _action(monkeypatch, False)
    patch_encoder(monkeypatch, encoding_at_distance(0.3))
    assert main._evaluate_challenge(PROMPT, [FRAME] * 20, BASELINE) == "action_failed"


def test_face_failure_is_reported_before_action_failure(monkeypatch):
    _action(monkeypatch, False)
    patch_encoder(monkeypatch, encoding_at_distance(0.8))
    assert main._evaluate_challenge(PROMPT, [FRAME] * 20, BASELINE) == "face_mismatch"


def test_a_second_face_fails(monkeypatch):
    _action(monkeypatch, True)
    patch_encoder(monkeypatch, face_count=2)
    assert main._evaluate_challenge(PROMPT, [FRAME] * 20, BASELINE) == "multiple_faces"


def test_one_mismatching_sample_among_matches_fails(monkeypatch):
    _action(monkeypatch, True)
    seq = itertools.cycle([encoding_at_distance(0.2)] * 4 + [encoding_at_distance(0.9)])
    patch_encoder(monkeypatch, lambda: next(seq))
    assert main._evaluate_challenge(PROMPT, [FRAME] * 20, BASELINE) == "face_mismatch"


def test_no_frames_and_no_challenge(monkeypatch):
    _action(monkeypatch, True)
    patch_encoder(monkeypatch)
    assert main._evaluate_challenge(PROMPT, [], BASELINE) == "no_frames"
    assert main._evaluate_challenge(None, [FRAME] * 5, BASELINE) == "no_challenge"


def test_face_check_samples_evenly_and_caps_dlib_work(monkeypatch):
    """~50 challenge frames, but dlib runs on at most JOIN_MAX_FRAMES of
    them, spread across the whole response."""
    _action(monkeypatch, True)
    frames = [f"frame-{i}" for i in range(50)]
    examined = []
    real_decode = main._decode_frame

    def tracking_decode(data):
        examined.append(data)
        return real_decode(FRAME)

    monkeypatch.setattr(main, "_decode_frame", tracking_decode)
    calls = []

    def counting(frame_bgr):
        calls.append(1)
        return {"encoding": list(BASELINE), "face_count": 1, "elapsed_ms": 0.0}

    monkeypatch.setattr(ml_signals, "encode_face", counting)
    assert main._evaluate_challenge(PROMPT, frames, BASELINE) == main.CHALLENGE_PASSED

    assert len(calls) == escalation.JOIN_MAX_FRAMES
    sampled = examined[:escalation.JOIN_MAX_FRAMES]
    assert sampled[0] == "frame-0" and sampled[-1] == "frame-49"


# ── Over the socket ─────────────────────────────────────────────────────────

def _call_token():
    main.CALL_TOKENS[TOKEN] = {
        "phone": "9555500051", "member_id": "mid-chal", "name": "Eve",
        "room_id": None, "created": main.time.time(), "baseline": BASELINE,
        "tracker": main.EscalationTracker(),
        "challenge_prompt": None, "challenge_started_at": None, "revoked": False,
    }
    return TOKEN


def _to_challenge(client, monkeypatch):
    """No face for the grace period (patched to 0) -> yellow + challenge."""
    monkeypatch.setattr(escalation, "NO_FACE_YELLOW_SECONDS", 0.0)
    patch_encoder(monkeypatch, face_count=0)
    ws_cm = client.websocket_connect(f"/call/monitor?token={_call_token()}")
    ws = ws_cm.__enter__()
    assert ws.receive_json()["type"] == "status"
    ws.send_json({"type": "frame", "frame": FRAME})
    assert ws.receive_json()["state"] == "yellow"
    assert ws.receive_json()["type"] == "challenge"
    return ws_cm, ws


def _close(ws_cm):
    try:
        ws_cm.__exit__(None, None, None)
    except Exception:
        pass


def test_passing_challenge_status_says_passed(monkeypatch):
    client = TestClient(main.app)
    ws_cm, ws = _to_challenge(client, monkeypatch)
    try:
        _action(monkeypatch, True)
        patch_encoder(monkeypatch, encoding_at_distance(0.3))
        ws.send_json({"type": "challenge_response", "frames": [FRAME] * 10})
        status = ws.receive_json()
        assert status["state"] == "green"
        assert status["detail"] == "passed"
    finally:
        _close(ws_cm)


def test_someone_else_doing_the_action_goes_red_with_face_mismatch(monkeypatch):
    client = TestClient(main.app)
    ws_cm, ws = _to_challenge(client, monkeypatch)
    try:
        _action(monkeypatch, True)
        patch_encoder(monkeypatch, encoding_at_distance(0.8))
        ws.send_json({"type": "challenge_response", "frames": [FRAME] * 10})
        status = ws.receive_json()
        assert status["state"] == "red"
        assert status["detail"] == "face_mismatch"
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
        assert exc.value.code == 4403
    finally:
        _close(ws_cm)
    assert main.CALL_TOKENS[TOKEN]["revoked"] is True


def test_the_look_alike_loop_is_closed_end_to_end(monkeypatch):
    """Doubtful face -> yellow -> the same doubtful face does the action ->
    red, not green."""
    client = TestClient(main.app)
    _action(monkeypatch, True)
    patch_encoder(monkeypatch, encoding_at_distance(0.55))
    with client.websocket_connect(f"/call/monitor?token={_call_token()}") as ws:
        ws.receive_json()
        for _ in range(escalation.TRIGGER_COUNT):
            ws.send_json({"type": "frame", "frame": FRAME})
            state = ws.receive_json()["state"]
        assert state == "yellow"
        assert ws.receive_json()["type"] == "challenge"
        ws.send_json({"type": "challenge_response", "frames": [FRAME] * 10})
        status = ws.receive_json()
    assert status["state"] == "red"
    assert status["detail"] == "face_mismatch"


def test_timeout_status_says_timeout(monkeypatch):
    monkeypatch.setattr(main, "CHALLENGE_TIMEOUT_SECONDS", 0.3)
    monkeypatch.setattr(main, "MONITOR_POLL_SECONDS", 0.05)
    client = TestClient(main.app)
    ws_cm, ws = _to_challenge(client, monkeypatch)
    try:
        status = ws.receive_json()
        assert status["state"] == "red"
        assert status["detail"] == "timeout"
    finally:
        _close(ws_cm)


def test_debug_passed_is_labelled_as_debug(monkeypatch):
    monkeypatch.setenv("DEBUG_METRICS", "1")
    client = TestClient(main.app)
    ws_cm, ws = _to_challenge(client, monkeypatch)
    try:
        ws.send_json({"type": "challenge_response", "passed": True})
        status = ws.receive_json()
        assert status["state"] == "green"
        assert status["detail"] == "debug_passed"
    finally:
        _close(ws_cm)
