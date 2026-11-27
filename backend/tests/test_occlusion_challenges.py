"""Occlusion challenges: the evaluator (from deepshield-updates) and how the
integration branch issues and resolves them.

No real faces or hands anywhere: landmarks are synthetic, and MediaPipe,
the dlib encoder and the evaluator are mocked in the integration tests.
"""
import time

import numpy as np
import pytest
from starlette.websockets import WebSocketDisconnect

import api.main as main
import escalation
import rooms
from _helpers import BASELINE, FRAME, encoding_at_distance, patch_encoder
from validators.occlusionChallenge import (
    OCCLUSION_PROMPTS,
    OcclusionChallengeEvaluator,
)


@pytest.fixture(autouse=True)
def clear_call_tokens():
    main.CALL_TOKENS.clear()
    yield
    main.CALL_TOKENS.clear()


@pytest.fixture()
def client():
    from fastapi.testclient import TestClient

    return TestClient(main.app)


def _face():
    points = [(0.5, 0.5, 0.0) for _ in range(478)]
    points[10] = (0.5, 0.18, 0.0)
    points[152] = (0.5, 0.82, 0.0)
    points[234] = (0.2, 0.5, 0.0)
    points[454] = (0.8, 0.5, 0.0)

    left_eye = (263, 362, 386, 374, 385, 387, 380, 373, 390, 249)
    right_eye = (33, 133, 159, 145, 158, 153, 154, 144, 163, 7)
    mouth = (61, 291, 13, 14, 78, 308, 0, 17, 81, 311, 402, 178)
    nose_mouth = (1, 2, 98, 327, 168, 6, 197, 195, 5, 4, 94, 331)
    for index, (x, y) in zip(left_eye, [
        (0.63, 0.41), (0.69, 0.41), (0.66, 0.39), (0.66, 0.44),
        (0.65, 0.39), (0.67, 0.39), (0.67, 0.44), (0.65, 0.44),
        (0.68, 0.42), (0.62, 0.42),
    ]):
        points[index] = (x, y, 0.0)
    for index, (x, y) in zip(right_eye, [
        (0.31, 0.41), (0.37, 0.41), (0.34, 0.39), (0.34, 0.44),
        (0.33, 0.39), (0.35, 0.39), (0.35, 0.44), (0.33, 0.44),
        (0.36, 0.42), (0.32, 0.42),
    ]):
        points[index] = (x, y, 0.0)
    for index, (x, y) in zip(mouth, [
        (0.42, 0.68), (0.58, 0.68), (0.50, 0.67), (0.50, 0.72),
        (0.44, 0.69), (0.56, 0.69), (0.50, 0.68), (0.50, 0.71),
        (0.45, 0.70), (0.55, 0.70), (0.54, 0.71), (0.46, 0.71),
    ]):
        points[index] = (x, y, 0.0)
    for index, (x, y) in zip(nose_mouth, [
        (0.50, 0.55), (0.50, 0.58), (0.43, 0.57), (0.57, 0.57),
        (0.50, 0.53), (0.50, 0.60), (0.50, 0.56), (0.50, 0.59),
        (0.50, 0.61), (0.50, 0.62), (0.45, 0.60), (0.55, 0.60),
    ]):
        points[index] = (x, y, 0.0)
    return points


def _hand(x_min, x_max, y_min, y_max):
    return [
        (
            x_min + (x_max - x_min) * (index % 7) / 6,
            y_min + (y_max - y_min) * (index // 7) / 2,
            0.0,
        )
        for index in range(21)
    ]


def _eye_hand(left=True):
    return _hand(0.60, 0.72, 0.36, 0.47) if left else _hand(0.28, 0.40, 0.36, 0.47)


def _run_cover_challenge(prompt, covering_hands):
    evaluator = OcclusionChallengeEvaluator(prompt)
    face = _face()
    evaluator.process_frame(face, [])
    for _ in range(3):
        evaluator.process_frame(face, covering_hands)
    for _ in range(2):
        evaluator.process_frame(face, [])
    return evaluator


def _call_session(token, **overrides):
    tracker = escalation.EscalationTracker()
    record = {
        "phone": "9876543210",
        "member_id": f"member-{token}",
        "name": "Test User",
        "room_id": None,
        "created": time.time(),
        "tracker": tracker,
        "challenge_prompt": None,
        "challenge_started_at": None,
        "revoked": False,
    }
    record.update(overrides)
    main.CALL_TOKENS[token] = record
    return record


def test_left_eye_occlusion_requires_cover_and_release():
    evaluator = _run_cover_challenge("cover_left_eye", [_eye_hand()])

    assert evaluator.finish()["status"] == "passed"


def test_right_eye_occlusion_requires_cover_and_release():
    evaluator = _run_cover_challenge(
        "cover_right_eye",
        [_eye_hand(left=False)],
    )

    assert evaluator.finish()["status"] == "passed"


def test_wrong_eye_does_not_pass_left_eye_challenge():
    evaluator = _run_cover_challenge("cover_left_eye", [_eye_hand(left=False)])

    assert evaluator.finish()["status"] == "failed"


def test_mouth_occlusion_is_verified():
    mouth_hand = _hand(0.40, 0.60, 0.63, 0.75)
    evaluator = _run_cover_challenge("cover_mouth", [mouth_hand])

    assert evaluator.finish()["status"] == "passed"


def test_nose_and_mouth_occlusion_is_verified():
    nose_mouth_hand = _hand(0.38, 0.62, 0.51, 0.75)
    evaluator = _run_cover_challenge("cover_nose_mouth", [nose_mouth_hand])

    assert evaluator.finish()["status"] == "passed"


def test_hand_movement_across_face_is_directionally_verified():
    evaluator = OcclusionChallengeEvaluator("move_hand_left_to_right")
    face = _face()
    for center_x in (0.08, 0.20, 0.40, 0.60, 0.80, 0.92):
        evaluator.process_frame(face, [_hand(center_x - 0.02, center_x + 0.02, 0.44, 0.56)])

    assert evaluator.finish()["status"] == "passed"


def test_hand_movement_right_to_left_is_directionally_verified():
    evaluator = OcclusionChallengeEvaluator("move_hand_right_to_left")
    face = _face()
    for center_x in (0.92, 0.80, 0.60, 0.40, 0.20, 0.08):
        evaluator.process_frame(face, [_hand(center_x - 0.02, center_x + 0.02, 0.44, 0.56)])

    assert evaluator.finish()["status"] == "passed"


def test_hand_not_detected_does_not_pass():
    evaluator = OcclusionChallengeEvaluator("cover_right_eye")
    for _ in range(6):
        evaluator.process_frame(_face(), [])

    assert evaluator.finish()["status"] == "failed"


def test_face_not_detected_is_insufficient_camera_quality():
    evaluator = OcclusionChallengeEvaluator("cover_mouth")
    progress = evaluator.process_frame(None, [])

    assert progress["status"] == "insufficient_camera_quality"
    assert evaluator.finish()["status"] == "insufficient_camera_quality"


def test_multiple_hands_accepts_correct_hand_without_combining_landmarks():
    evaluator = _run_cover_challenge(
        "cover_left_eye",
        [_eye_hand(left=False), _eye_hand()],
    )

    assert evaluator.finish()["status"] == "passed"


def test_poor_quality_is_insufficient_not_failed():
    evaluator = OcclusionChallengeEvaluator("cover_mouth")
    progress = evaluator.process_frame(_face(), [], quality_ok=False)

    assert progress["status"] == "insufficient_camera_quality"
    assert evaluator.finish()["status"] == "insufficient_camera_quality"


def test_camera_movement_resets_evidence_as_insufficient():
    evaluator = OcclusionChallengeEvaluator("cover_left_eye")
    face = _face()
    evaluator.process_frame(face, [])
    moved_face = list(face)
    moved_face[10] = (0.8, 0.18, 0.0)
    moved_face[152] = (0.8, 0.82, 0.0)
    moved_face[234] = (0.5, 0.5, 0.0)
    moved_face[454] = (1.0, 0.5, 0.0)

    result = evaluator.process_frame(moved_face, [_eye_hand()])

    assert result["status"] == "insufficient_camera_quality"


def test_timeout_has_a_distinct_failure_reason():
    evaluator = OcclusionChallengeEvaluator("cover_left_eye")
    for _ in range(5):
        evaluator.process_frame(_face(), [])

    result = evaluator.finish(timed_out=True)

    assert result["status"] == "failed"
    assert result["reason_code"] == "challenge_timeout"


# ════════════════════════════════════════════════════════════════════════════
# Integration branch: selection, evaluation, failure handling
# ════════════════════════════════════════════════════════════════════════════

@pytest.fixture(autouse=True)
def no_debug(monkeypatch):
    monkeypatch.delenv("DEBUG_METRICS", raising=False)


# ── Which prompt a yellow entry gets ────────────────────────────────────────

def test_selection_prefers_occlusion_and_never_repeats_it_back_to_back(monkeypatch):
    monkeypatch.setattr(main, "OCCLUSION_CHALLENGES_ENABLED", True)
    session = {}
    previous = None
    for _ in range(30):
        prompt = main._select_challenge_prompt(session)
        assert prompt in OCCLUSION_PROMPTS
        assert prompt != previous
        previous = prompt


def test_selection_stays_occlusion_after_an_occlusion_failure(monkeypatch):
    """A failed occlusion challenge does not downgrade the next one (raised
    by a peer's re-check) to a regular prompt: still occlusion, a different
    one."""
    monkeypatch.setattr(main, "OCCLUSION_CHALLENGES_ENABLED", True)
    session = {"last_occlusion_prompt": "cover_mouth"}
    for _ in range(20):
        prompt = main._select_challenge_prompt(dict(session))
        assert prompt in OCCLUSION_PROMPTS
        assert prompt != "cover_mouth"


def test_selection_is_regular_when_occlusion_is_disabled(monkeypatch):
    monkeypatch.setattr(main, "OCCLUSION_CHALLENGES_ENABLED", False)
    assert main._select_challenge_prompt({}) in main.sessions.PROMPTS


def test_occlusion_challenge_message_fields():
    msg = main.challenge_message("cover_mouth")
    assert msg["kind"] == escalation.CHALLENGE_OCCLUSION
    assert msg["instruction"] == OCCLUSION_PROMPTS["cover_mouth"]
    assert msg["duration_seconds"] == main.OCCLUSION_CAPTURE_SECONDS
    assert msg["reason"] == "yellow"
    regular = main.challenge_message("blink_smile")
    assert regular["kind"] == escalation.CHALLENGE_REGULAR


def test_there_is_no_periodic_challenge_setting():
    assert not hasattr(main, "CHALLENGE_INTERVAL_SECONDS")


# ── _evaluate_occlusion_challenge ───────────────────────────────────────────

class _FakeEvaluator:
    """Stands in for OcclusionChallengeEvaluator: the action result is set by
    the test."""
    action_passes = True

    def __init__(self, prompt, required_frames=3, release_frames=2):
        self.frames = 0

    def process_frame(self, face, hands, quality_ok=True):
        self.frames += 1
        return {"status": "hand_detected", "reason_code": "x"}

    def finish(self, timed_out=False):
        return {"status": "passed" if self.action_passes else "failed",
                "reason_code": "x", "valid_frames": self.frames}


@pytest.fixture
def occlusion_cv(monkeypatch):
    """Frames named "clear-*" show a face and no hand; "hand-*" show a face
    with a hand over it. state["face_checked"] lists the frames the FACE
    CHECK decoded (everything decoded after the evaluator finished)."""
    state = {"last": None, "face_checked": [], "evaluating": True}
    real_decode = main._decode_frame

    def decode(data):
        state["last"] = data
        if not state["evaluating"]:
            state["face_checked"].append(data)
        return real_decode(FRAME)

    def hands(frame):
        return [object()] if str(state["last"]).startswith("hand") else []

    original_finish = _FakeEvaluator.finish

    def finish(self, timed_out=False):
        state["evaluating"] = False
        return original_finish(self, timed_out)

    monkeypatch.setattr(_FakeEvaluator, "finish", finish)
    monkeypatch.setattr(_FakeEvaluator, "action_passes", True)
    monkeypatch.setattr(main, "_decode_frame", decode)
    monkeypatch.setattr(main, "OcclusionChallengeEvaluator", _FakeEvaluator)
    monkeypatch.setattr(main.cv_engine, "extract_landmarks", lambda frame: object())
    monkeypatch.setattr(main.cv_engine, "extract_hand_landmarks", hands)
    monkeypatch.setattr(main.cv_engine, "occlusion_frame_quality", lambda frame: True)
    return state


FRAMES = ([f"clear-{i}" for i in range(6)] + [f"hand-{i}" for i in range(8)]
          + [f"clear-{i}" for i in range(6, 10)])


def test_occlusion_passes_with_action_and_matching_face(monkeypatch, occlusion_cv):
    patch_encoder(monkeypatch, encoding_at_distance(0.3))
    assert main._evaluate_challenge("cover_left_eye", FRAMES, BASELINE) == main.CHALLENGE_PASSED


def test_occlusion_face_check_uses_only_fully_visible_frames(monkeypatch, occlusion_cv):
    patch_encoder(monkeypatch, encoding_at_distance(0.3))
    main._evaluate_challenge("cover_mouth", FRAMES, BASELINE)
    checked = occlusion_cv["face_checked"]
    assert checked, "the face was never checked"
    assert len(checked) <= escalation.JOIN_MAX_FRAMES
    assert all(name.startswith("clear-") for name in checked), checked


def test_occlusion_by_someone_else_fails_face_mismatch(monkeypatch, occlusion_cv):
    patch_encoder(monkeypatch, encoding_at_distance(0.8))
    assert main._evaluate_challenge("cover_mouth", FRAMES, BASELINE) == "face_mismatch"


def test_occlusion_without_the_action_fails(monkeypatch, occlusion_cv):
    monkeypatch.setattr(_FakeEvaluator, "action_passes", False)
    patch_encoder(monkeypatch, encoding_at_distance(0.3))
    assert main._evaluate_challenge("cover_mouth", FRAMES, BASELINE) == "action_failed"


def test_occlusion_with_the_face_never_fully_visible_fails_no_face(monkeypatch, occlusion_cv):
    patch_encoder(monkeypatch, encoding_at_distance(0.3))
    frames = [f"hand-{i}" for i in range(10)]
    assert main._evaluate_challenge("cover_mouth", frames, BASELINE) == "no_face"


def test_occlusion_with_no_frames_fails(occlusion_cv):
    assert main._evaluate_challenge("cover_mouth", [], BASELINE) == "no_frames"


# ── EscalationTracker: OCCLUSION_FAILURE_ACTION ─────────────────────────────

def _yellow_tracker():
    tracker = escalation.EscalationTracker()
    for _ in range(escalation.TRIGGER_COUNT):
        tracker.feed_score({"score": 0.7})
    assert tracker.state == escalation.YELLOW
    return tracker


def test_default_occlusion_failure_action_is_yellow_flag():
    assert escalation.OCCLUSION_FAILURE_ACTION == "yellow_flag"


def test_occlusion_failure_with_yellow_flag_stays_yellow_and_flags(monkeypatch):
    monkeypatch.setattr(escalation, "OCCLUSION_FAILURE_ACTION", "yellow_flag")
    tracker = _yellow_tracker()
    state = tracker.challenge_response(False, escalation.CHALLENGE_OCCLUSION)
    assert state == escalation.YELLOW
    assert tracker.flag() == escalation.FLAG_RECHECK_FAILED
    assert tracker.challenge_pending is False


def test_occlusion_failure_with_red_goes_red(monkeypatch):
    monkeypatch.setattr(escalation, "OCCLUSION_FAILURE_ACTION", "red")
    tracker = _yellow_tracker()
    assert tracker.challenge_response(False, escalation.CHALLENGE_OCCLUSION) == escalation.RED


def test_regular_failure_is_red_whatever_the_occlusion_action(monkeypatch):
    for action in ("yellow_flag", "red"):
        monkeypatch.setattr(escalation, "OCCLUSION_FAILURE_ACTION", action)
        tracker = _yellow_tracker()
        assert tracker.challenge_response(False, escalation.CHALLENGE_REGULAR) == escalation.RED


def test_a_passed_challenge_clears_the_flag():
    tracker = _yellow_tracker()
    tracker.challenge_response(False, escalation.CHALLENGE_OCCLUSION)
    assert tracker.request_recheck() is True
    assert tracker.challenge_response(True) == escalation.GREEN
    assert tracker.flag() is None


def test_bad_frames_still_go_red_while_flagged():
    tracker = _yellow_tracker()
    tracker.challenge_response(False, escalation.CHALLENGE_OCCLUSION)
    for _ in range(escalation.TRIGGER_COUNT):
        tracker.feed_score({"score": 0.1})
    assert tracker.state == escalation.RED


# ── Over the socket ─────────────────────────────────────────────────────────

def _monitor_token(token, member_id, room_id=None, phone="9555500071", name="Ola"):
    main.CALL_TOKENS[token] = {
        "phone": phone, "member_id": member_id, "name": name,
        "room_id": room_id, "created": time.time(), "baseline": BASELINE,
        "tracker": escalation.EscalationTracker(),
        "challenge_prompt": None, "challenge_started_at": None, "revoked": False,
    }
    return token


def _no_face_to_yellow(ws, monkeypatch):
    monkeypatch.setattr(escalation, "NO_FACE_YELLOW_SECONDS", 0.0)
    patch_encoder(monkeypatch, face_count=0)
    ws.send_json({"type": "frame", "frame": FRAME})
    assert ws.receive_json()["state"] == "yellow"
    challenge = ws.receive_json()
    assert challenge["type"] == "challenge"
    return challenge


def test_entering_yellow_issues_an_occlusion_challenge(client, monkeypatch):
    token = _monitor_token("occ-1", "mid-occ1")
    with client.websocket_connect(f"/call/monitor?token={token}") as ws:
        ws.receive_json()
        challenge = _no_face_to_yellow(ws, monkeypatch)
    assert challenge["kind"] == "occlusion"
    assert challenge["prompt"] in OCCLUSION_PROMPTS
    assert challenge["reason"] == "yellow"


def test_failed_occlusion_stays_yellow_and_the_room_sees_the_flag(client, monkeypatch, occlusion_cv):
    monkeypatch.setattr(_FakeEvaluator, "action_passes", False)
    room_id = rooms.create_room()
    rooms.join_room(room_id, "mid-occ-a", "9555500072", "Ann")
    rooms.join_room(room_id, "mid-occ-b", "9555500073", "Ben")
    token_a = _monitor_token("occ-a", "mid-occ-a", room_id, "9555500072", "Ann")
    token_b = _monitor_token("occ-b", "mid-occ-b", room_id, "9555500073", "Ben")

    with client.websocket_connect(f"/call/monitor?token={token_b}") as ws_b:
        assert ws_b.receive_json()["type"] == "room_snapshot"
        assert ws_b.receive_json()["type"] == "status"
        with client.websocket_connect(f"/call/monitor?token={token_a}") as ws_a:
            assert ws_a.receive_json()["type"] == "room_snapshot"
            assert ws_a.receive_json()["type"] == "status"
            assert ws_b.receive_json()["state"] == "green"

            _no_face_to_yellow(ws_a, monkeypatch)
            update = ws_b.receive_json()
            assert (update["state"], update["flag"]) == ("yellow", None)

            patch_encoder(monkeypatch, encoding_at_distance(0.3))
            ws_a.send_json({"type": "challenge_response", "frames": FRAMES})
            status = ws_a.receive_json()
            assert (status["state"], status["detail"]) == ("yellow", "action_failed")

            update = ws_b.receive_json()
            assert update["member_id"] == "mid-occ-a"
            assert (update["state"], update["flag"]) == ("yellow", "recheck_failed")
    assert main.CALL_TOKENS[token_a]["revoked"] is False


def test_failed_occlusion_goes_red_when_the_action_is_red(client, monkeypatch, occlusion_cv):
    monkeypatch.setattr(escalation, "OCCLUSION_FAILURE_ACTION", "red")
    monkeypatch.setattr(_FakeEvaluator, "action_passes", False)
    token = _monitor_token("occ-red", "mid-occ-red")
    with client.websocket_connect(f"/call/monitor?token={token}") as ws:
        ws.receive_json()
        _no_face_to_yellow(ws, monkeypatch)
        patch_encoder(monkeypatch, encoding_at_distance(0.3))
        ws.send_json({"type": "challenge_response", "frames": FRAMES})
        status = ws.receive_json()
        assert (status["state"], status["detail"]) == ("red", "action_failed")
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
    assert exc.value.code == 4403


def test_occlusion_timeout_follows_the_occlusion_action(client, monkeypatch):
    monkeypatch.setattr(main, "CHALLENGE_TIMEOUT_SECONDS", 0.3)
    monkeypatch.setattr(main, "MONITOR_POLL_SECONDS", 0.05)
    token = _monitor_token("occ-timeout", "mid-occ-to")
    with client.websocket_connect(f"/call/monitor?token={token}") as ws:
        ws.receive_json()
        _no_face_to_yellow(ws, monkeypatch)
        status = ws.receive_json()
    assert (status["state"], status["detail"]) == ("yellow", "timeout")
    assert main.CALL_TOKENS[token]["tracker"].flag() == escalation.FLAG_RECHECK_FAILED


def test_passed_occlusion_returns_to_green(client, monkeypatch, occlusion_cv):
    token = _monitor_token("occ-pass", "mid-occ-pass")
    with client.websocket_connect(f"/call/monitor?token={token}") as ws:
        ws.receive_json()
        _no_face_to_yellow(ws, monkeypatch)
        patch_encoder(monkeypatch, encoding_at_distance(0.3))
        ws.send_json({"type": "challenge_response", "frames": FRAMES})
        status = ws.receive_json()
    assert (status["state"], status["detail"]) == ("green", "passed")
