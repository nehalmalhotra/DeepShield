import itertools
import threading
import time
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor

import pytest

import sessions
import livekit_monitoring as monitoring
from validators.liveBehavioralAccumulator import LiveBehavioralAccumulator
from livekit import rtc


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


class _ClockReading:
    """A frame timestamp read when process() converts it, i.e. inside the
    accumulator's lock, the way a real frame clock is read at processing
    time. Any thread arrival order then yields strictly increasing
    timestamps, so the test does not depend on the scheduler's order."""

    def __init__(self, clock):
        self.clock = clock

    def __float__(self):
        return next(self.clock)


def test_concurrent_processing_is_serialized():
    accumulator = LiveBehavioralAccumulator()
    call = {"live_behavioral_accumulator": accumulator}
    clock = itertools.count(100.0, 10.0)

    # Every accepted frame passes through _remember inside the critical
    # section. Count how many threads are in there at once; the short sleep
    # makes an overlap near-certain if process() were not serialized.
    inside = {"now": 0, "max": 0}
    inside_guard = threading.Lock()
    remember = accumulator._remember

    def tracked_remember(*args, **kwargs):
        with inside_guard:
            inside["now"] += 1
            inside["max"] = max(inside["max"], inside["now"])
        try:
            time.sleep(0.001)
            return remember(*args, **kwargs)
        finally:
            with inside_guard:
                inside["now"] -= 1

    accumulator._remember = tracked_remember

    def process(index):
        return sessions.process_live_behavioral_frame(
            call,
            _landmarks(),
            _ClockReading(clock),
            frame_id=f"frame-{index}",
            frame_sequence_index=index,
            frame_hash=f"hash-{index}",
        )

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(process, range(20)))

    assert inside["max"] == 1
    assert [r["frame_quality_status"] for r in results].count("invalid") == 0
    snapshot = sessions.snapshot_live_behavioral(call)
    assert snapshot["quality"]["total_received_frames"] == 20  # no lost update
    assert snapshot["quality"]["valid_frames"] == 20
    assert snapshot["quality"]["duplicate_frames"] == 0
    assert snapshot["quality"]["invalid_frames"] == 0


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


@pytest.mark.parametrize(
    ("profile", "expected_status"),
    [(None, "missing"), ({"status": "provisional"}, "provisional")],
)
def test_non_established_baseline_never_produces_behavioral_risk(
    monkeypatch, profile, expected_status
):
    monkeypatch.setattr(
        monitoring,
        "load_established_behavioral_baseline",
        lambda _profile: {"status": "unavailable", "snapshot": None},
    )
    monkeypatch.setattr(monitoring.cv_engine, "occlusion_frame_quality", lambda _frame: True)
    monkeypatch.setattr(
        monitoring.cv_engine,
        "extract_landmarks_with_face_count",
        lambda _frame: (_landmarks(), 1),
    )
    monkeypatch.setattr(monitoring.cv_engine, "estimate_gaze", lambda _landmarks: (0.0, 0.0))
    baseline_status, baseline_load = monitoring._profile_baseline(profile)
    frame = rtc.VideoFrame(
        16,
        16,
        rtc.VideoBufferType.RGB24,
        bytes([100, 120, 140] * 16 * 16),
    )

    result = monitoring.process_livekit_video_frame(
        frame,
        {},
        baseline_load,
        1000.0,
        "track-a:1",
        "hash-a",
    )

    assert baseline_status == expected_status
    assert result["valid"] is True
    assert result["risk"] is None
