from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pytest
from pydantic import ValidationError

import api.main as main
import sessions
from test_support import reveal_for_verify
from validators.behavioralFeatures import (
    BehavioralFeatureExtractor,
    validate_frame_quality,
)
from validators.landmarkUtils import getMAR, getNormalizedEAR, getPitch, getRoll, getYaw


Point = namedtuple("Point", "x y z")


def _landmarks(eye_opening=0.04, nose_x=0.5, nose_y=0.5, roll_slope=0.0):
    points = [Point(0.5, 0.5, 0.0) for _ in range(478)]
    for index, x, y in (
        (234, 0.2, 0.5), (454, 0.8, 0.5),
        (10, 0.5, 0.25), (152, 0.5, 0.75),
        (1, nose_x, nose_y),
        (61, 0.4, 0.6), (291, 0.6, 0.6),
        (13, 0.5, 0.60), (14, 0.5, 0.64),
    ):
        points[index] = Point(x, y, 0.0)

    half_opening = eye_opening / 2.0
    eye_coordinates = (
        (33, 0.30, 0.4), (133, 0.40, 0.4),
        (160, 0.33, 0.4 - half_opening), (158, 0.37, 0.4 - half_opening),
        (153, 0.37, 0.4 + half_opening), (144, 0.33, 0.4 + half_opening),
        (362, 0.60, 0.4 + roll_slope), (263, 0.70, 0.4 + roll_slope),
        (385, 0.63, 0.4 - half_opening + roll_slope),
        (387, 0.67, 0.4 - half_opening + roll_slope),
        (373, 0.67, 0.4 + half_opening + roll_slope),
        (380, 0.63, 0.4 + half_opening + roll_slope),
    )
    for index, x, y in eye_coordinates:
        points[index] = Point(x, y, 0.0)
    return points


def _scaled(landmarks, scale):
    return [
        Point(
            0.5 + (point.x - 0.5) * scale,
            0.5 + (point.y - 0.5) * scale,
            point.z * scale,
        )
        for point in landmarks
    ]


def test_normalized_ear_uses_both_vertical_pairs_and_is_scale_invariant():
    landmarks = _landmarks(eye_opening=0.04)

    assert getNormalizedEAR(landmarks) == pytest.approx(0.4)
    assert getNormalizedEAR(_scaled(landmarks, 0.5)) == pytest.approx(0.4)


def test_mar_is_normalized_and_head_pose_helpers_are_available():
    landmarks = _landmarks(nose_x=0.56, nose_y=0.55, roll_slope=0.05)

    assert getMAR(landmarks) == pytest.approx(0.2)
    assert getMAR(_scaled(landmarks, 0.5)) == pytest.approx(0.2)
    assert getYaw(landmarks) == pytest.approx(-0.1)
    assert getPitch(landmarks) == pytest.approx(0.1)
    assert getRoll(landmarks) == pytest.approx(9.462322, abs=1e-5)


def test_frame_quality_rejects_missing_nonfinite_and_degenerate_landmarks():
    assert validate_frame_quality(None)["reasons"] == ("landmarks_missing",)
    assert "insufficient_landmarks" in validate_frame_quality([])["reasons"]

    nonfinite = _landmarks()
    nonfinite[33] = Point(float("nan"), 0.4, 0.0)
    assert "non_finite_landmark" in validate_frame_quality(nonfinite)["reasons"]

    out_of_frame = _landmarks()
    out_of_frame[33] = Point(-0.2, 0.4, 0.0)
    assert "landmark_out_of_frame" in validate_frame_quality(out_of_frame)["reasons"]

    degenerate = _landmarks()
    degenerate[133] = degenerate[33]
    degenerate[263] = degenerate[362]
    assert "degenerate_eye_width" in validate_frame_quality(degenerate)["reasons"]


def test_blink_events_include_duration_interval_and_window_frequency():
    extractor = BehavioralFeatureExtractor(
        closed_ear_threshold=0.15,
        open_ear_threshold=0.25,
    )
    open_face = _landmarks(eye_opening=0.04)
    closed_face = _landmarks(eye_opening=0.01)
    samples = [
        (0, open_face),
        (100, closed_face),
        (200, open_face),
        (600, open_face),
        (700, closed_face),
        (800, open_face),
        (1200, open_face),
    ]

    results = [extractor.process(face, timestamp) for timestamp, face in samples]

    first_blink = results[2]["blink_event"]
    second_blink = results[5]["blink_event"]
    assert first_blink == {
        "start_ms": 100.0,
        "end_ms": 200.0,
        "duration_ms": 100.0,
        "inter_blink_interval_ms": None,
    }
    assert second_blink == {
        "start_ms": 700.0,
        "end_ms": 800.0,
        "duration_ms": 100.0,
        "inter_blink_interval_ms": 600.0,
    }
    assert results[5]["blink_frequency_hz"] is None
    assert results[-1]["blink_count"] == 2
    assert results[-1]["blink_frequency_hz"] == pytest.approx(2 / 1.2)
    assert results[-1]["blink_frequency_per_minute"] == pytest.approx(100.0)
    assert results[-1]["timestamp_ms"] == 1200.0


def test_blink_requires_open_closed_open_and_invalid_frames_reset_partial_cycle():
    extractor = BehavioralFeatureExtractor(
        closed_ear_threshold=0.15,
        open_ear_threshold=0.25,
    )
    open_face = _landmarks(eye_opening=0.04)
    closed_face = _landmarks(eye_opening=0.01)

    extractor.process(closed_face, 0)
    opened = extractor.process(open_face, 100)
    assert opened["blink_count"] == 0

    extractor.process(open_face, 200)
    extractor.process(closed_face, 300)
    invalid = extractor.process(None, 350)
    reopened = extractor.process(open_face, 400)

    assert invalid["quality"]["valid"] is False
    assert invalid["ear"] is None
    assert reopened["blink_event"] is None
    assert reopened["blink_count"] == 0


def test_missing_monotonic_timestamp_is_invalid_without_feature_values():
    extractor = BehavioralFeatureExtractor()

    observation = extractor.process(_landmarks(), None)

    assert observation["quality"]["valid"] is False
    assert "invalid_timestamp" in observation["quality"]["reasons"]
    assert observation["ear"] is None
    assert observation["mar"] is None


def test_minimum_observation_window_must_be_positive():
    with pytest.raises(ValueError, match="invalid_observation_window"):
        BehavioralFeatureExtractor(minimum_window_ms=0)


def test_non_monotonic_timestamps_and_large_gaps_reset_the_window():
    extractor = BehavioralFeatureExtractor(
        closed_ear_threshold=0.15,
        open_ear_threshold=0.25,
    )
    face = _landmarks()

    extractor.process(face, 100)
    out_of_order = extractor.process(face, 90)
    assert "non_monotonic_timestamp" in out_of_order["quality"]["reasons"]

    extractor.process(face, 200)
    after_gap = extractor.process(face, 2000)
    assert after_gap["observation_window_ms"] == 0
    assert after_gap["blink_frequency_hz"] is None


def test_verify_prompt_rejects_mismatched_metadata_arrays():
    with pytest.raises(ValidationError, match="frame_timestamp_length_mismatch"):
        main.VerifyPromptRequest(
            session_id="session",
            prompt_index=0,
            frames=["frame-0", "frame-1"],
            timestamps=[100.0],
        )

    with pytest.raises(ValidationError, match="invalid_frame_sequence"):
        main.VerifyPromptRequest(
            session_id="session",
            prompt_index=0,
            frames=["frame-0", "frame-1"],
            monotonic_timestamps=[1.0, 2.0],
            frame_ids=["id-0", "id-1"],
            frame_indices=[1, 0],
            attempt_number=1,
        )

    with pytest.raises(ValidationError, match="monotonic_timestamp_length_mismatch"):
        main.VerifyPromptRequest(
            session_id="session",
            prompt_index=0,
            frames=["frame-0", "frame-1"],
            monotonic_timestamps=[1.0],
        )

    with pytest.raises(ValidationError, match="duplicate_frame_id_in_request"):
        main.VerifyPromptRequest(
            session_id="session",
            prompt_index=0,
            frames=["frame-0", "frame-1"],
            frame_ids=["same-id", "same-id"],
            frame_indices=[0, 1],
        )


def test_behavioral_attempts_track_metadata_quality_and_duration_separately():
    session_id, session = sessions.create_session(phone="9876543210", prompt_count=2)
    session["prompts"] = ["blink_smile", "blink_nod"]
    face = _landmarks()

    try:
        first_attempt = sessions.begin_behavioral_attempt(
            session, session_id, 0, 1
        )
        first = sessions.record_behavioral_frame(
            session, first_attempt, "prompt0-a1-f0", 0, "content-a",
            face, 100.0,
        )
        second = sessions.record_behavioral_frame(
            session, first_attempt, "prompt0-a1-f1", 1, "content-b",
            face, 1100.0,
        )
        sessions.close_behavioral_attempt(session, first_attempt)

        retry = sessions.begin_behavioral_attempt(session, session_id, 0, 2)
        retry_frame = sessions.record_behavioral_frame(
            session, retry, "prompt0-a2-f0", 0, "content-c",
            face, 50.0,
        )
        other_prompt = sessions.begin_behavioral_attempt(
            session, session_id, 1, 1
        )
        other_prompt_frame = sessions.record_behavioral_frame(
            session, other_prompt, "prompt1-a1-f0", 0, "content-d",
            face, 10.0,
        )
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert first["session_id"] == session_id
    assert first["prompt_index"] == 0
    assert first["prompt_id"] == "blink_smile"
    assert first["attempt_number"] == 1
    assert first["frame_sequence_index"] == 0
    assert first["monotonic_timestamp_ms"] == 100.0
    assert first["frame_quality_status"] == "valid"
    assert second["observation_window_ms"] == pytest.approx(1000.0)
    assert first_attempt["observation_duration_ms"] == pytest.approx(1000.0)
    assert first_attempt["total_received_frames"] == 2
    assert first_attempt["valid_frames"] == 2
    assert retry["attempt_number"] == 2
    assert retry["observation_duration_ms"] == 0.0
    assert retry_frame["observation_window_ms"] == 0.0
    assert other_prompt["attempt_number"] == 1
    assert other_prompt_frame["observation_window_ms"] == 0.0


def test_duplicate_ids_and_repeated_image_content_are_not_feature_samples():
    session_id, session = sessions.create_session(phone="9876543210", prompt_count=1)
    face = _landmarks()
    attempt = sessions.begin_behavioral_attempt(session, session_id, 0, 1)

    try:
        first = sessions.record_behavioral_frame(
            session, attempt, "frame-0", 0, "same-pixels", face, 100.0
        )
        repeated_content = sessions.record_behavioral_frame(
            session, attempt, "frame-1", 1, "same-pixels", face, 200.0
        )
        repeated_id = sessions.record_behavioral_frame(
            session, attempt, "frame-0", 2, "different-pixels", face, 300.0
        )
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert first["frame_quality_status"] == "valid"
    assert repeated_content["frame_quality_status"] == "duplicate"
    assert "duplicate_frame_content" in repeated_content["quality"]["reasons"]
    assert repeated_content["ear"] is None
    assert repeated_id["frame_quality_status"] == "duplicate"
    assert "duplicate_frame_id" in repeated_id["quality"]["reasons"]
    assert attempt["total_received_frames"] == 3
    assert attempt["valid_frames"] == 1
    assert attempt["duplicate_frames"] == 2
    assert attempt["invalid_frames"] == 0


def test_invalid_frame_counts_as_invalid_and_does_not_extend_window():
    session_id, session = sessions.create_session(phone="9876543210", prompt_count=1)
    attempt = sessions.begin_behavioral_attempt(session, session_id, 0, 1)

    try:
        invalid = sessions.record_behavioral_frame(
            session, attempt, "invalid-frame", 0, None, None, 100.0
        )
        valid = sessions.record_behavioral_frame(
            session, attempt, "valid-frame", 1, "valid-content",
            _landmarks(), 1100.0,
        )
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert invalid["frame_quality_status"] == "invalid"
    assert invalid["ear"] is None
    assert valid["observation_window_ms"] == 0.0
    assert attempt["invalid_frames"] == 1
    assert attempt["valid_frames"] == 1
    assert attempt["observation_duration_ms"] == 0.0
    assert attempt["frame_quality_rejection_reasons"]["landmarks_missing"] == 1


def test_behavioral_windows_are_independent_between_sessions():
    first_id, first_session = sessions.create_session(
        phone="9876543210", prompt_count=1
    )
    second_id, second_session = sessions.create_session(
        phone="9876543211", prompt_count=1
    )
    first_attempt = sessions.begin_behavioral_attempt(
        first_session, first_id, 0, 1
    )
    second_attempt = sessions.begin_behavioral_attempt(
        second_session, second_id, 0, 1
    )

    try:
        for index, timestamp in enumerate((1000.0, 1250.0)):
            sessions.record_behavioral_frame(
                first_session, first_attempt, f"first-{index}", index,
                f"first-content-{index}", _landmarks(), timestamp,
            )
        for index, timestamp in enumerate((5000.0, 5400.0)):
            sessions.record_behavioral_frame(
                second_session, second_attempt, f"second-{index}", index,
                f"second-content-{index}", _landmarks(), timestamp,
            )
    finally:
        sessions.SESSIONS.pop(first_id, None)
        sessions.SESSIONS.pop(second_id, None)

    assert first_attempt["observation_duration_ms"] == pytest.approx(250.0)
    assert second_attempt["observation_duration_ms"] == pytest.approx(400.0)
    assert first_attempt["observations"][0]["session_id"] == first_id
    assert second_attempt["observations"][0]["session_id"] == second_id


def test_concurrent_requests_for_same_session_serialize_behavioral_collection(monkeypatch):
    session_id, session = sessions.create_session(phone="9876543210", prompt_count=1)
    session["prompts"] = ["blink_smile"]
    session["participant_id"] = "member-test"
    session["enrollment_consent"] = {
        "version": main.ENROLLMENT_CONSENT_VERSION,
        "consented_at": datetime.now(timezone.utc),
    }
    monkeypatch.setattr(
        main, "_decode_frame", lambda _data: np.zeros((8, 8, 3), dtype=np.uint8)
    )
    monkeypatch.setattr(main.cv_engine, "extract_landmarks", lambda _frame: _landmarks())
    monkeypatch.setattr(main.cv_engine, "validate_prompt", lambda *_args: False)
    monkeypatch.setattr(main, "_compute_reaction_ms", lambda *_args: None)
    monkeypatch.setattr(main, "_debug_metrics_enabled", lambda: False)

    timing = reveal_for_verify(main, "9876543210", session_id, 0, 1,
                               reveal_monotonic_ms=5.0)

    def submit():
        return main._do_verify_prompt(
            "9876543210", session_id, 0, ["frame"], [1000.0], [], [], None,
            monotonic_timestamps=[10.0],
            frame_ids=["shared-frame-id"],
            frame_indices=[0],
            attempt_number=1,
            reveal_received_monotonic_ms=timing["reveal_received_monotonic_ms"],
        )

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(lambda _index: submit(), range(2)))
        attempt = session["behavioral_attempts"][(0, 1)]
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert all(result["ok"] is False for result in results)
    assert attempt["total_received_frames"] == 1
    assert attempt["valid_frames"] == 1
    assert attempt["duplicate_frames"] == 0
    assert attempt["invalid_frames"] == 0
    # One reveal allows one verify: the second request is refused before
    # it can touch the behavioral attempt.
    assert sorted(result["detail"] for result in results)[-1] == "not_revealed"


def test_enrollment_captures_timestamped_features_in_memory_only(monkeypatch):
    phone = "9876543210"
    session_id, session = sessions.create_session(phone=phone, prompt_count=1)
    session["prompts"][0] = "blink_smile"
    session["participant_id"] = "member-test"
    session["enrollment_consent"] = {
        "version": main.ENROLLMENT_CONSENT_VERSION,
        "consented_at": datetime.now(timezone.utc),
    }

    class MemoryCollection:
        def __init__(self):
            self.document = {"phone": phone, "name": "Example"}

        def find_one(self, query):
            return self.document if query.get("phone") == phone else None

        def update_one(self, _query, update):
            for key, value in update.get("$push", {}).items():
                self.document.setdefault(key, []).append(value)

    collection = MemoryCollection()
    monkeypatch.setattr(main, "users_collection", collection)
    monkeypatch.setattr(
        main, "_decode_frame", lambda _data: np.zeros((8, 8, 3), dtype=np.uint8)
    )
    monkeypatch.setattr(main.cv_engine, "extract_landmarks", lambda _frame: _landmarks())
    monkeypatch.setattr(main.cv_engine, "validate_prompt", lambda *_args: False)
    monkeypatch.setattr(main, "_compute_reaction_ms", lambda *_args: None)
    monkeypatch.setattr(main, "_debug_metrics_enabled", lambda: False)

    try:
        timing = reveal_for_verify(main, phone, session_id, 0, 1,
                                   reveal_monotonic_ms=123400.0)
        result = main._do_verify_prompt(
            phone, session_id, 0, ["frame"], [999999.0], [], [], None,
            monotonic_timestamps=[123456.0],
            frame_ids=["capture-1"],
            frame_indices=[0],
            attempt_number=1,
            reveal_received_monotonic_ms=timing["reveal_received_monotonic_ms"],
        )
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert result["ok"] is False
    observation = session["behavioral_observations"][0]
    assert observation["timestamp_ms"] == 123456.0
    assert observation["monotonic_timestamp_ms"] == 123456.0
    assert observation["session_id"] == session_id
    assert observation["prompt_index"] == 0
    assert observation["prompt_id"] == "blink_smile"
    assert observation["attempt_number"] == 1
    assert observation["frame_sequence_index"] == 0
    assert observation["frame_quality_status"] == "valid"
    assert observation["quality"]["valid"] is True
    assert observation["ear"] == pytest.approx(0.4)
    assert "face_encoding" not in collection.document
    assert "baseline" not in collection.document
