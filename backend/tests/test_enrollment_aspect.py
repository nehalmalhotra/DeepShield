"""Live landmarks are rescaled to the participant's stored enrollment aspect."""

import logging

import pytest
from livekit import rtc

import livekit_monitoring as monitoring
from validators.behavioralProfile import build_behavioral_profile, capture_resolution
from validators.landmarkUtils import getNormalizedEAR

from tests.test_behavioral_profile import _attempt, _observation
from tests.test_livekit_monitoring import _landmarks


def _session(resolution):
    attempt = _attempt(
        "prompt",
        [_observation(0.0, 0.0, None), _observation(1200.0, 1200.0, 0.0)],
        blink_count=0,
    )
    if resolution is not None:
        attempt["capture_resolution"] = resolution
    return {
        "prompts": ["prompt"],
        "prompt_results_by_index": [{"ok": True, "attempt_number": 1}],
        "behavioral_attempts": {(0, 1): attempt},
    }


def test_profile_stores_the_enrollment_capture_resolution():
    profile = build_behavioral_profile(_session({"width": 1280, "height": 720}), "s1")

    assert profile["capture_resolution"] == {"width": 1280, "height": 720}
    assert profile["enrollment_sessions"][0]["capture_resolution"] == {
        "width": 1280,
        "height": 720,
    }


def test_latest_session_resolution_wins_and_old_one_is_kept_if_missing():
    first = build_behavioral_profile(_session({"width": 640, "height": 480}), "s1")
    second = build_behavioral_profile(
        _session({"width": 1280, "height": 720}), "s2", previous_profile=first
    )
    third = build_behavioral_profile(_session(None), "s3", previous_profile=second)

    assert second["capture_resolution"] == {"width": 1280, "height": 720}
    assert third["capture_resolution"] == {"width": 1280, "height": 720}


@pytest.mark.parametrize(
    "value",
    [None, {}, {"width": 0, "height": 480}, {"width": "640", "height": 480}, {"width": True, "height": 1}],
)
def test_invalid_resolutions_are_not_stored(value):
    assert capture_resolution(value) is None
    profile = build_behavioral_profile(_session(value), "s1")
    assert "capture_resolution" not in profile


def test_stored_resolution_sets_the_live_target_aspect(caplog):
    with caplog.at_level(logging.WARNING, logger="deepshield.livekit_monitoring"):
        aspect = monitoring._enrollment_aspect(
            {"status": "established", "capture_resolution": {"width": 1280, "height": 720}},
            "ROOM01",
            "member-a",
        )
    assert aspect == pytest.approx(16 / 9)
    assert "4:3 fallback" not in caplog.text


def test_profile_without_resolution_falls_back_to_4_3_with_a_warning(caplog):
    with caplog.at_level(logging.WARNING, logger="deepshield.livekit_monitoring"):
        aspect = monitoring._enrollment_aspect({"status": "established"}, "ROOM01", "member-a")
    assert aspect == pytest.approx(4 / 3)
    assert "No stored enrollment capture resolution" in caplog.text
    assert "member-a" in caplog.text


def test_no_profile_needs_no_warning(caplog):
    with caplog.at_level(logging.WARNING, logger="deepshield.livekit_monitoring"):
        assert monitoring._enrollment_aspect(None, "ROOM01", "member-a") == pytest.approx(4 / 3)
    assert caplog.text == ""


def _live_ear(monkeypatch, frame_width, frame_height, enrollment_aspect):
    landmarks = _landmarks()
    monkeypatch.setattr(monitoring.cv_engine, "occlusion_frame_quality", lambda _f: True)
    monkeypatch.setattr(
        monitoring.cv_engine, "extract_landmarks_with_face_count", lambda _f: (landmarks, 1)
    )
    monkeypatch.setattr(monitoring.cv_engine, "estimate_gaze", lambda _l: (0.0, 0.0))
    frame = rtc.VideoFrame(
        frame_width,
        frame_height,
        rtc.VideoBufferType.RGB24,
        bytes([120] * frame_width * frame_height * 3),
    )
    result = monitoring.process_livekit_video_frame(
        frame, {}, {"status": "unavailable", "snapshot": None},
        1000.0, "t:1", "h1", False, None, enrollment_aspect,
    )
    return result["measurements"]["ear"], getNormalizedEAR(landmarks)


def test_live_frame_matching_the_enrollment_aspect_is_not_rescaled(monkeypatch):
    live, raw = _live_ear(monkeypatch, 64, 36, 16 / 9)
    assert live == pytest.approx(raw)


def test_live_frame_is_rescaled_from_its_aspect_to_the_enrollment_aspect(monkeypatch):
    live, raw = _live_ear(monkeypatch, 64, 36, 4 / 3)
    # EAR scales with width/height: 16:9 -> 4:3 divides it by (16/9)/(4/3).
    assert live == pytest.approx(raw / ((16 / 9) / (4 / 3)))
