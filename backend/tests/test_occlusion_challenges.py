import time

import numpy as np
import pytest

import api.main as main
from test_support import stub_mediapipe
import escalation
from validators.occlusionChallenge import (
    OCCLUSION_PROMPTS,
    EnrollmentOcclusionEvaluator,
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


def test_enrollment_occlusion_requires_a_hand_overlapping_the_face():
    face = _face()
    hand = _hand(0.35, 0.65, 0.30, 0.70)
    evaluator = EnrollmentOcclusionEvaluator(required_frames=3)

    passed = evaluator.evaluate(
        [face, face, face, face, face],
        [[], [hand], [hand], [hand], []],
        [1, 1, 1, 1, 1],
    )
    absent_hand = evaluator.evaluate(
        [face, face, face, face, face],
        [[], [], [], [], []],
        [1, 1, 1, 1, 1],
    )

    assert passed["passed"] is True
    assert absent_hand["passed"] is False


def test_enrollment_occlusion_can_use_lost_landmarks_only_with_overlapping_hand():
    face = _face()
    hand = _hand(0.35, 0.65, 0.30, 0.70)
    evaluator = EnrollmentOcclusionEvaluator(required_frames=2)

    result = evaluator.evaluate(
        [face, None, None, face],
        [[], [hand], [hand], []],
        [1, 0, 0, 1],
    )

    assert result["passed"] is True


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


def test_either_eye_passes_direction_neutral_eye_challenge():
    evaluator = _run_cover_challenge("cover_left_eye", [_eye_hand(left=False)])

    assert evaluator.finish()["status"] == "passed"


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


def test_direction_neutral_hand_movement_accepts_either_direction():
    evaluator = OcclusionChallengeEvaluator("move_hand_left_to_right")
    face = _face()
    for center_x in (0.92, 0.80, 0.60, 0.40, 0.20, 0.08):
        evaluator.process_frame(
            face, [_hand(center_x - 0.02, center_x + 0.02, 0.44, 0.56)],
        )

    assert evaluator.finish()["status"] == "passed"


def test_call_occlusion_prompt_labels_do_not_expose_a_direction():
    assert OCCLUSION_PROMPTS
    for label in OCCLUSION_PROMPTS.values():
        assert "left" not in label.lower()
        assert "right" not in label.lower()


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


def test_scheduler_forces_occlusion_in_each_group_of_three(monkeypatch):
    monkeypatch.setattr(main.random, "choice", lambda values: values[0])
    call_session = {"challenge_opportunities": 0}
    prompts = [
        main._select_live_challenge_prompt(call_session)
        for _ in range(9)
    ]

    for start in range(0, len(prompts), 3):
        assert any(prompt in OCCLUSION_PROMPTS for prompt in prompts[start:start + 3])


def test_scheduler_avoids_immediate_occlusion_type_repetition(monkeypatch):
    monkeypatch.setattr(main.random, "choice", lambda values: values[0])
    call_session = {
        "challenge_opportunities": 2,
        "last_occlusion_prompt": "cover_left_eye",
    }

    prompt = main._select_live_challenge_prompt(call_session)

    assert prompt in OCCLUSION_PROMPTS
    assert prompt != "cover_left_eye"


def test_periodic_challenge_timing_is_jittered(monkeypatch):
    monkeypatch.setattr(main, "CHALLENGE_INTERVAL_SECONDS", 100.0)
    monkeypatch.setattr(main.random, "uniform", lambda lower, upper: 0.8)

    assert main._next_challenge_delay() == 80.0


def test_call_sessions_keep_independent_pending_evaluators(monkeypatch):
    monkeypatch.setattr(main.random, "choice", lambda values: values[0])
    first = _call_session("occlusion-session-one", challenge_opportunities=2)
    second = _call_session("occlusion-session-two", challenge_opportunities=2)

    first_message = main._issue_live_challenge(first)
    second_message = main._issue_live_challenge(second)

    assert first_message["challenge_id"] != second_message["challenge_id"]
    assert first["occlusion_challenge"]["evaluator"] is not second["occlusion_challenge"]["evaluator"]
    first["occlusion_challenge"]["evaluator"].process_frame(_face(), [])
    assert first["occlusion_challenge"]["evaluator"].valid_frames == 1
    assert second["occlusion_challenge"]["evaluator"].valid_frames == 0


def test_reconnect_reissues_same_pending_occlusion_challenge(client, monkeypatch):
    token = "occlusion-reconnect-test"
    record = _call_session(token, challenge_opportunities=2)
    monkeypatch.setattr(main.random, "choice", lambda values: values[0])
    challenge = main._issue_live_challenge(record)
    challenge_id = challenge["challenge_id"]

    with client.websocket_connect(f"/call/monitor?token={token}") as websocket:
        assert websocket.receive_json()["type"] == "status"
        reissued = websocket.receive_json()
        assert reissued["type"] == "occlusion_challenge"
        assert reissued["challenge_id"] == challenge_id

    active = record["occlusion_challenge"]
    _, metadata_error = main._occlusion_frame_metadata(
        record,
        {
            "challenge_id": challenge_id,
            "frame_id": "pre-reconnect-frame",
            "frame_sequence": 8,
            "monotonic_timestamp_ms": 100.0,
        },
        np.zeros((8, 8, 3), dtype=np.uint8),
    )
    assert metadata_error is None

    with client.websocket_connect(f"/call/monitor?token={token}") as websocket:
        assert websocket.receive_json()["type"] == "status"
        reissued = websocket.receive_json()
        assert reissued["challenge_id"] == challenge_id
        assert reissued["next_frame_sequence"] == 9
        websocket.send_json({
            "type": "occlusion_finish",
            "challenge_id": challenge_id,
        })
        result = websocket.receive_json()
        assert result["type"] == "occlusion_result"
        assert result["status"] == "insufficient_camera_quality"
        assert record["revoked"] is False

        websocket.send_json({
            "type": "occlusion_finish",
            "challenge_id": challenge_id,
        })
        assert websocket.receive_json()["detail"] == "challenge_replayed"

    main.CALL_TOKENS.pop(token, None)


def test_failed_occlusion_does_not_revoke_call_or_change_detector_state(client):
    token = "occlusion-failure-test"
    record = _call_session(token)
    challenge = {
        "challenge_id": "failed-occlusion-id",
        "prompt": "cover_left_eye",
        "started_at": time.time(),
        "evaluator": OcclusionChallengeEvaluator("cover_left_eye"),
        "frame_ids": set(),
        "frame_hashes": set(),
        "last_frame_sequence": None,
        "last_timestamp_ms": None,
    }
    for _ in range(5):
        challenge["evaluator"].process_frame(_face(), [])
    record["occlusion_challenge"] = challenge

    with client.websocket_connect(f"/call/monitor?token={token}") as websocket:
        assert websocket.receive_json()["state"] == "unknown"
        assert websocket.receive_json()["type"] == "occlusion_challenge"
        websocket.send_json({
            "type": "occlusion_finish",
            "challenge_id": challenge["challenge_id"],
        })
        result = websocket.receive_json()

    assert result["status"] == "failed"
    assert record["revoked"] is False
    assert record["tracker"].state == "unknown"
    main.CALL_TOKENS.pop(token, None)


def test_occlusion_frame_content_replay_is_not_accepted(monkeypatch, client):
    token = "occlusion-frame-replay-test"
    record = _call_session(token)
    challenge = {
        "challenge_id": "active-occlusion-id",
        "prompt": "cover_left_eye",
        "started_at": time.time(),
        "evaluator": OcclusionChallengeEvaluator("cover_left_eye"),
        "frame_ids": set(),
        "frame_hashes": set(),
        "last_frame_sequence": None,
        "last_timestamp_ms": None,
    }
    record["occlusion_challenge"] = challenge
    image = np.full((16, 16, 3), 100, dtype=np.uint8)
    monkeypatch.setattr(main, "_decode_frame", lambda _data: image)
    stub_mediapipe(monkeypatch, lambda _frame: _face())
    monkeypatch.setattr(main.cv_engine, "extract_hand_landmarks", lambda _frame: [])
    monkeypatch.setattr(main.cv_engine, "occlusion_frame_quality", lambda _frame: True)

    with client.websocket_connect(f"/call/monitor?token={token}") as websocket:
        assert websocket.receive_json()["type"] == "status"
        assert websocket.receive_json()["type"] == "occlusion_challenge"
        websocket.send_json({
            "type": "occlusion_frame",
            "challenge_id": challenge["challenge_id"],
            "frame": "frame-a",
            "frame_id": "frame-1",
            "frame_sequence": 1,
            "monotonic_timestamp_ms": 100.0,
        })
        assert websocket.receive_json()["status"] == "waiting_for_action"
        websocket.send_json({
            "type": "occlusion_frame",
            "challenge_id": challenge["challenge_id"],
            "frame": "frame-b",
            "frame_id": "frame-2",
            "frame_sequence": 2,
            "monotonic_timestamp_ms": 200.0,
        })
        replay = websocket.receive_json()
        assert replay["status"] == "insufficient_camera_quality"
        assert replay["reason_code"] == "replayed_or_out_of_order_frame"

    assert challenge["evaluator"].valid_frames == 1
    main.CALL_TOKENS.pop(token, None)


def test_occlusion_frame_metadata_rejects_non_monotonic_sequences():
    call_session = _call_session("occlusion-metadata-test")
    challenge = {
        "challenge_id": "metadata-challenge",
        "prompt": "cover_left_eye",
        "started_at": time.time(),
        "evaluator": OcclusionChallengeEvaluator("cover_left_eye"),
        "frame_ids": set(),
        "frame_hashes": set(),
        "last_frame_sequence": None,
        "last_timestamp_ms": None,
    }
    call_session["occlusion_challenge"] = challenge

    first, first_error = main._occlusion_frame_metadata(
        call_session,
        {
            "challenge_id": "metadata-challenge",
            "frame_id": "metadata-1",
            "frame_sequence": 10,
            "monotonic_timestamp_ms": 100.0,
        },
        np.zeros((8, 8, 3), dtype=np.uint8),
    )
    second, second_error = main._occlusion_frame_metadata(
        call_session,
        {
            "challenge_id": "metadata-challenge",
            "frame_id": "metadata-2",
            "frame_sequence": 11,
            "monotonic_timestamp_ms": 90.0,
        },
        np.ones((8, 8, 3), dtype=np.uint8),
    )

    assert first is challenge and first_error is None
    assert second is challenge
    assert second_error == "replayed_or_out_of_order_frame"
