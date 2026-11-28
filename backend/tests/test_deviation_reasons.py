"""Deviation reason codes and the live-path fixes behind Problem 1."""

import asyncio
import logging
from collections import namedtuple

import pytest
from livekit import rtc

import livekit_monitoring as monitoring
import rooms
from validators.behavioralRisk import assess_live_behaviour
from validators.landmarkUtils import getNormalizedEAR
from validators.liveBehavioralAccumulator import LiveBehavioralAccumulator

from tests.test_behavioral_risk import _baseline, _live, _quality
from tests.test_livekit_monitoring import _landmarks, _room_with_members


Point = namedtuple("Point", "x y z")

_ASSESSED = {"status": "low_risk", "risk": 0.1, "coverage": 1.0, "reason_codes": []}


def _reason(**overrides):
    arguments = {
        "user_found": True,
        "baseline_status": "established",
        "baseline_reason_codes": [],
        "last_valid_age_seconds": 0.5,
        "risk": _ASSESSED,
        "track_status": "subscribed",
    }
    arguments.update(overrides)
    return monitoring.deviation_unavailable_reason(**arguments)


# ── reason codes ──────────────────────────────────────────────────────────

@pytest.mark.parametrize(
    "overrides, expected",
    [
        ({"user_found": False}, "ID_MISMATCH"),
        ({"baseline_status": "missing"}, "NO_BASELINE"),
        ({"baseline_status": "unavailable"}, "NO_BASELINE"),
        ({"baseline_status": "provisional"}, "BASELINE_PROVISIONAL"),
        ({"last_valid_age_seconds": None}, "STALE_FRAMES"),
        ({"last_valid_age_seconds": 10.0}, "STALE_FRAMES"),
        ({"risk": None}, "INSUFFICIENT_WINDOW"),
        (
            {"risk": {"status": "insufficient", "reason_codes": ["insufficient_valid_frames"]}},
            "INSUFFICIENT_WINDOW",
        ),
        ({}, None),
    ],
)
def test_each_unmet_precondition_has_an_explicit_reason(overrides, expected):
    reason, _details = _reason(**overrides)
    assert reason == expected


def test_first_unmet_precondition_wins():
    reason, _ = _reason(user_found=False, baseline_status="provisional", risk=None)
    assert reason == "ID_MISMATCH"
    reason, _ = _reason(baseline_status="provisional", last_valid_age_seconds=None)
    assert reason == "BASELINE_PROVISIONAL"


def test_insufficient_window_carries_the_underlying_codes():
    reason, details = _reason(
        risk={"status": "insufficient", "reason_codes": ["poor_quality_invalid_frames"]}
    )
    assert reason == "INSUFFICIENT_WINDOW"
    assert details == ["poor_quality_invalid_frames"]


def _pipeline(room_id, service, **kwargs):
    monitor = monitoring.RoomMonitor(service, room_id)
    member = rooms.get_room(room_id)["members"]["member-a"]
    defaults = {
        "baseline_status": "established",
        "baseline_load": {"status": "available", "snapshot": None, "reason_codes": []},
    }
    defaults.update(kwargs)
    return monitoring.ParticipantPipeline(
        monitor,
        "member-a",
        member,
        defaults.pop("baseline_status"),
        defaults.pop("baseline_load"),
        **defaults,
    )


def _in_loop(body):
    async def run():
        room_id = _room_with_members(("member-a", "Alice"))
        service = monitoring.LiveKitMonitoringService()
        try:
            body(room_id, service)
        finally:
            await service.close()

    asyncio.run(run())


def test_summary_puts_the_reason_first_and_never_a_value(caplog):
    def body(room_id, service):
        pipeline = _pipeline(
            room_id,
            service,
            baseline_status="provisional",
            baseline_load={"status": "unavailable", "reason_codes": ["provisional_profile"]},
            baseline_log_detail=["requires_3_eligible_sessions"],
        )
        # Even a previously assessed risk must not leak through as a value.
        pipeline.latest_risk = dict(_ASSESSED)

        with caplog.at_level(logging.WARNING, logger="deepshield.livekit_monitoring"):
            summary = pipeline.summary()
            pipeline.summary()  # unchanged reason: logged only once

        assert summary["behavioral_deviation"] is None
        assert summary["behavioral_risk"]["status"] == "insufficient"
        assert summary["behavioral_risk"]["reason_codes"] == [
            "BASELINE_PROVISIONAL",
            "provisional_profile",
        ]
        logged = [r.getMessage() for r in caplog.records if "deviation" in r.getMessage()]
        assert len(logged) == 1
        assert "reason=BASELINE_PROVISIONAL" in logged[0]
        assert "requires_3_eligible_sessions" in logged[0]

    _in_loop(body)


def test_summary_reports_a_value_only_when_every_precondition_holds():
    def body(room_id, service):
        pipeline = _pipeline(room_id, service)
        pipeline.latest_risk = dict(_ASSESSED)

        assert pipeline.summary()["behavioral_risk"]["reason_codes"][0] == "STALE_FRAMES"

        pipeline.last_valid_monotonic = monitoring.time.monotonic()
        summary = pipeline.summary()
        assert summary["behavioral_deviation"] == pytest.approx(0.1)
        assert summary["behavioral_risk"]["status"] == "low_risk"

    _in_loop(body)


def test_unknown_identity_reports_id_mismatch():
    def body(room_id, service):
        pipeline = _pipeline(
            room_id,
            service,
            baseline_status="missing",
            baseline_load={"status": "unavailable", "reason_codes": ["missing_profile"]},
            user_found=False,
        )
        assert pipeline.summary()["behavioral_risk"]["reason_codes"][0] == "ID_MISMATCH"

    _in_loop(body)


# ── blink exclusion ───────────────────────────────────────────────────────

def test_zero_blink_rate_cannot_create_deviation_when_excluded():
    live = _live()
    live["blink"] = {
        "completed_blink_count": 0,
        "duration_ms": [],
        "inter_blink_interval_ms": [],
        "frequency_per_minute": [0.0, 0.0, 0.0],
    }

    included = assess_live_behaviour(_baseline(), live, _quality())
    excluded = assess_live_behaviour(
        _baseline(),
        live,
        _quality(),
        excluded_features=monitoring.LIVE_EXCLUDED_BEHAVIORAL_FEATURES,
    )

    # Without exclusion the fabricated 0/min reads as maximal deviation.
    assert included["feature_details"]["blink.frequency_per_minute"]["deviation"] == 1.0
    assert not any(key.startswith("blink.") for key in excluded["feature_details"])
    assert not any(key.startswith("blink.") for key in excluded["missing_features"])
    # Coverage is over the five measurable features, all present.
    assert excluded["coverage"] == pytest.approx(1.0)
    assert excluded["status"] == "low_risk"
    assert excluded["risk"] < included["risk"]


# ── aspect ratio ──────────────────────────────────────────────────────────

def _scaled_x(points, factor):
    return [Point(0.5 + (p.x - 0.5) * factor, p.y, p.z) for p in points]


def test_widescreen_landmarks_are_rescaled_to_enrollment_geometry():
    enrollment = _landmarks()  # as seen in a 4:3 frame
    # The same face in a 16:9 frame of the same height spans fewer
    # normalized x units: x is divided by a 4/3-times-wider frame.
    widescreen = _scaled_x(enrollment, (4 / 3) / (16 / 9))

    assert getNormalizedEAR(widescreen) == pytest.approx(
        getNormalizedEAR(enrollment) * (16 / 9) / (4 / 3)
    )
    corrected = monitoring._landmarks_in_enrollment_aspect(widescreen, 640, 360)
    assert getNormalizedEAR(corrected) == pytest.approx(getNormalizedEAR(enrollment))
    assert monitoring._landmarks_in_enrollment_aspect(enrollment, 640, 480) is enrollment


# ── windowed quality gates ────────────────────────────────────────────────

def test_quality_ratios_recover_once_bad_frames_leave_the_window():
    accumulator = LiveBehavioralAccumulator(window_ms=2000.0)
    timestamp = 0.0
    for index in range(20):  # a bad start: no face at all
        accumulator.process(None, timestamp, frame_id=f"bad-{index}", frame_hash=f"b{index}")
        timestamp += 200.0
    for index in range(15):  # then 3 s of good frames
        accumulator.process(_landmarks(), timestamp, frame_id=f"ok-{index}", frame_hash=f"o{index}")
        timestamp += 200.0

    quality = accumulator.snapshot()["quality"]
    assert quality["invalid_frames"] == 20  # cumulative counter unchanged
    assert quality["window_invalid_frames"] == 0
    assert quality["window_valid_frames"] == quality["window_received_frames"]

    windowed = monitoring._windowed_quality(quality)
    assert windowed["invalid_frames"] == 0
    assert windowed["total_received_frames"] == quality["window_received_frames"]


# ── head pose units ───────────────────────────────────────────────────────

def test_head_pose_roll_survives_sanitizing_and_blink_rate_is_absent(monkeypatch):
    landmarks = _landmarks()
    monkeypatch.setattr(monitoring.cv_engine, "occlusion_frame_quality", lambda _f: True)
    monkeypatch.setattr(
        monitoring.cv_engine,
        "extract_landmarks_with_face_count",
        lambda _f: (landmarks, 1),
    )
    monkeypatch.setattr(monitoring.cv_engine, "estimate_gaze", lambda _l: (0.0, 0.0))
    frame = rtc.VideoFrame(32, 24, rtc.VideoBufferType.RGB24, bytes([120] * 32 * 24 * 3))

    result = monitoring.process_livekit_video_frame(
        frame, {}, {"status": "unavailable", "snapshot": None}, 1000.0, "t:1", "h1"
    )

    pose = result["measurements"]["head_pose"]
    assert set(pose) == {"yaw", "pitch", "roll"}
    assert pose["roll"] == pytest.approx(0.0)
    assert result["measurements"]["blink_frequency_per_minute"] is None

    room_id = "ROOM01"
    event = monitoring._empty_summary(room_id, "member-a")
    event["live_features"] = result["measurements"]
    sanitized = monitoring._sanitize_summary(event, room_id, "member-a")
    assert sanitized["live_features"]["head_pose"]["roll"] == pytest.approx(0.0)
    assert sanitized["live_features"]["blink_frequency_per_minute"] is None
