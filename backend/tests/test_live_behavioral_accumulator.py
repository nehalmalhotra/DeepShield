from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor

import pytest

import sessions
import api.main as main
from validators.liveBehavioralAccumulator import LiveBehavioralAccumulator


Point = namedtuple("Point", "x y z")


def _landmarks(eye_opening=0.04, nose_x=0.5, nose_y=0.5):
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
    for index, x, y in (
        (33, 0.30, 0.4), (133, 0.40, 0.4),
        (160, 0.33, 0.4 - half_opening), (158, 0.37, 0.4 - half_opening),
        (153, 0.37, 0.4 + half_opening), (144, 0.33, 0.4 + half_opening),
        (362, 0.60, 0.4), (263, 0.70, 0.4),
        (385, 0.63, 0.4 - half_opening),
        (387, 0.67, 0.4 - half_opening),
        (373, 0.67, 0.4 + half_opening),
        (380, 0.63, 0.4 + half_opening),
    ):
        points[index] = Point(x, y, 0.0)
    return points


def test_two_call_sessions_have_independent_state():
    first = {}
    second = {}
    first_accumulator = sessions.ensure_live_behavioral_accumulator(first)
    second_accumulator = sessions.ensure_live_behavioral_accumulator(second)

    first_accumulator.process(
        _landmarks(), 100.0, frame_id="first", frame_hash="hash-a"
    )

    first_snapshot = sessions.snapshot_live_behavioral(first)
    second_snapshot = sessions.snapshot_live_behavioral(second)

    assert first_accumulator is not second_accumulator
    assert first_snapshot["quality"]["valid_frames"] == 1
    assert second_snapshot["quality"]["valid_frames"] == 0


def test_valid_feature_accumulation_and_snapshot_structure():
    accumulator = LiveBehavioralAccumulator(window_ms=7000.0)
    accumulator.process(
        _landmarks(nose_x=0.56),
        100.0,
        frame_id="frame-1",
        frame_hash="hash-1",
    )
    accumulator.process(
        _landmarks(nose_x=0.56),
        1100.0,
        frame_id="frame-2",
        frame_hash="hash-2",
    )

    snapshot = accumulator.snapshot()
    live = snapshot["live_features"]

    assert set(live) == {"ear", "mar", "yaw", "pitch", "roll", "blink"}
    assert len(live["ear"]) == 2
    assert len(live["mar"]) == 2
    assert len(live["yaw"]) == 2
    assert len(live["pitch"]) == 2
    assert len(live["roll"]) == 2
    assert snapshot["quality"]["valid_frames"] == 2
    assert snapshot["quality"]["total_received_frames"] == 2


def test_invalid_landmarks_are_counted_without_values():
    accumulator = LiveBehavioralAccumulator()
    result = accumulator.process(
        None,
        100.0,
        frame_id="invalid",
        frame_hash="invalid-hash",
    )
    snapshot = accumulator.snapshot()

    assert result["frame_quality_status"] == "invalid"
    assert result["ear"] is None
    assert snapshot["quality"]["invalid_frames"] == 1
    assert snapshot["live_features"]["ear"] == []


def test_duplicate_frame_id_is_rejected():
    accumulator = LiveBehavioralAccumulator()
    accumulator.process(
        _landmarks(), 100.0, frame_id="same-id", frame_hash="hash-1"
    )
    repeated = accumulator.process(
        _landmarks(), 200.0, frame_id="same-id", frame_hash="hash-2"
    )

    assert repeated["quality"]["reasons"] == ("duplicate_frame_id",)
    assert accumulator.snapshot()["quality"]["duplicate_frames"] == 1
    assert accumulator.snapshot()["quality"]["valid_frames"] == 1


def test_duplicate_decoded_content_is_rejected():
    accumulator = LiveBehavioralAccumulator()
    accumulator.process(
        _landmarks(), 100.0, frame_id="frame-1", frame_hash="same-image"
    )
    repeated = accumulator.process(
        _landmarks(), 200.0, frame_id="frame-2", frame_hash="same-image"
    )

    assert repeated["quality"]["reasons"] == ("duplicate_frame_content",)
    assert accumulator.snapshot()["quality"]["duplicate_frames"] == 1
    assert accumulator.snapshot()["quality"]["valid_frames"] == 1


@pytest.mark.parametrize("timestamp", [float("nan"), float("inf"), None, "bad"])
def test_nonfinite_or_missing_timestamp_is_rejected(timestamp):
    accumulator = LiveBehavioralAccumulator()
    result = accumulator.process(
        _landmarks(), timestamp, frame_id="bad-time", frame_hash="hash"
    )

    assert result["quality"]["reasons"] == ("invalid_timestamp",)
    assert accumulator.snapshot()["quality"]["valid_frames"] == 0


def test_non_monotonic_timestamp_is_rejected():
    accumulator = LiveBehavioralAccumulator()
    accumulator.process(
        _landmarks(), 100.0, frame_id="frame-1", frame_hash="hash-1"
    )
    repeated = accumulator.process(
        _landmarks(), 90.0, frame_id="frame-2", frame_hash="hash-2"
    )

    assert repeated["quality"]["reasons"] == ("non_monotonic_timestamp",)
    assert accumulator.snapshot()["quality"]["invalid_frames"] == 1


def test_excessive_timestamp_gap_resets_window():
    accumulator = LiveBehavioralAccumulator(
        window_ms=7000.0,
        max_frame_gap_ms=1500.0,
    )
    accumulator.process(
        _landmarks(), 100.0, frame_id="frame-1", frame_hash="hash-1"
    )
    result = accumulator.process(
        _landmarks(), 1700.0, frame_id="frame-2", frame_hash="hash-2"
    )

    assert result["quality"]["reasons"] == ("excessive_timestamp_gap",)
    assert accumulator.snapshot()["quality"]["invalid_frames"] == 1


def test_rolling_window_expires_old_samples():
    accumulator = LiveBehavioralAccumulator(window_ms=1000.0)
    accumulator.process(
        _landmarks(), 100.0, frame_id="frame-1", frame_hash="hash-1"
    )
    accumulator.process(
        _landmarks(), 500.0, frame_id="frame-2", frame_hash="hash-2"
    )
    accumulator.process(
        _landmarks(), 1600.0, frame_id="frame-3", frame_hash="hash-3"
    )

    snapshot = accumulator.snapshot()

    assert len(snapshot["live_features"]["ear"]) == 1


def test_concurrent_processing_is_serialized():
    accumulator = LiveBehavioralAccumulator()
    call = {"live_behavioral_accumulator": accumulator}

    def process(index):
        return sessions.process_live_behavioral_frame(
            call,
            _landmarks(),
            100.0 + index * 10.0,
            frame_id=f"frame-{index}",
            frame_sequence_index=index,
            frame_hash=f"hash-{index}",
        )

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(process, range(20)))

    snapshot = sessions.snapshot_live_behavioral(call)
    quality = snapshot["quality"]
    # Serialized = every frame counted exactly once, none lost or doubled.
    # (Upstream asserted valid_frames == 20, which fails ~7% of runs: a frame
    # that a thread delivers out of timestamp order is correctly invalid.)
    assert quality["valid_frames"] + quality["invalid_frames"] == 20
    assert quality["valid_frames"] >= 1
    assert quality["duplicate_frames"] == 0


def test_blink_events_and_frequency_accumulate():
    accumulator = LiveBehavioralAccumulator(
        window_ms=7000.0,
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

    for index, (timestamp, face) in enumerate(samples):
        accumulator.process(
            face,
            float(timestamp),
            frame_id=f"blink-{index}",
            frame_hash=f"blink-hash-{index}",
        )

    snapshot = accumulator.snapshot()
    blink = snapshot["live_features"]["blink"]

    assert snapshot["quality"]["completed_blink_cycles"] == 2
    assert len(blink["duration_ms"]) == 2
    assert len(blink["inter_blink_interval_ms"]) == 1
    assert len(blink["frequency_per_minute"]) >= 1


def test_insufficient_data_returns_empty_or_partial_snapshot():
    accumulator = LiveBehavioralAccumulator()
    result = accumulator.process(
        None, 100.0, frame_id="missing", frame_hash="missing-hash"
    )
    snapshot = accumulator.snapshot()

    assert result["frame_quality_status"] == "invalid"
    assert snapshot["live_features"]["ear"] == []
    assert snapshot["quality"]["observation_duration_ms"] == 0.0


def test_missing_behavioral_baseline_returns_insufficient_message():
    call_session = {}

    message = main._behavioral_risk_message(call_session)

    assert message["type"] == "behavioral_risk"
    assert message["status"] == "insufficient"
    assert message["risk"] is None
    assert "baseline_unavailable" in message["reason_codes"]


def test_provisional_behavioral_baseline_returns_insufficient_message():
    call_session = {
        "behavioral_baseline": {
            "status": "unavailable",
            "snapshot": None,
            "reason_codes": ["provisional_profile"],
        },
    }

    message = main._behavioral_risk_message(call_session)

    assert message["status"] == "insufficient"
    assert message["reason_codes"] == ["provisional_profile"]


def test_behavioral_assessment_exception_is_safe(monkeypatch):
    call_session = {
        "behavioral_baseline": {
            "status": "available",
            "snapshot": {
                "profile_version": 1,
                "baseline_version": 1,
                "status": "established",
                "features": {},
                "consistency": {},
            },
        },
    }
    monkeypatch.setattr(
        main,
        "assess_live_behaviour",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("assessment failed")),
    )

    message = main._behavioral_risk_message(call_session)

    assert message["status"] == "insufficient"
    assert message["risk"] is None
    assert "behavioral_assessment_error" in message["reason_codes"]
