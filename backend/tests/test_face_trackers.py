"""Each monitored participant stream gets its own tracking-mode Face Mesh."""

import asyncio
from types import SimpleNamespace

import numpy as np
from livekit import rtc

import cv_engine
import livekit_monitoring as monitoring
import rooms

from tests.test_livekit_monitoring import _fake_track, _landmarks, _room_with_members


class FakeTracker:
    instances = []

    def __init__(self):
        self.closed = False
        self.frames = 0
        FakeTracker.instances.append(self)

    def process(self, _frame):
        assert not self.closed
        self.frames += 1
        return _landmarks(), 1

    def close(self):
        self.closed = True


class IdleVideoStream:
    def __init__(self, _track, **_kwargs):
        pass

    async def __anext__(self):
        await asyncio.Event().wait()

    async def aclose(self):
        return None


def test_each_stream_gets_its_own_tracker_closed_on_stop(monkeypatch):
    FakeTracker.instances = []
    monkeypatch.setattr(monitoring, "FACE_TRACKER_FACTORY", FakeTracker)
    monkeypatch.setattr(monitoring.rtc, "VideoStream", IdleVideoStream)
    room_id = _room_with_members(("member-a", "Alice"), ("member-b", "Bob"))
    service = monitoring.LiveKitMonitoringService()

    async def run():
        room_monitor = monitoring.RoomMonitor(service, room_id)
        room_monitor.loop = asyncio.get_running_loop()
        service.monitors[room_id] = room_monitor
        pipelines = {
            identity: monitoring.ParticipantPipeline(
                room_monitor,
                identity,
                rooms.get_room(room_id)["members"][identity],
                "missing",
                {"status": "unavailable"},
            )
            for identity in ("member-a", "member-b")
        }
        room_monitor.pipelines.update(pipelines)
        await pipelines["member-a"].start_track(_fake_track("track-a"))
        await pipelines["member-b"].start_track(_fake_track("track-b"))

        first_a = pipelines["member-a"].face_tracker
        assert first_a is not None
        assert first_a is not pipelines["member-b"].face_tracker

        # Track replacement (e.g. unmute/republish) closes the old tracker.
        await pipelines["member-a"].start_track(_fake_track("track-a2"))
        assert first_a.closed
        assert pipelines["member-a"].face_tracker is not first_a

        # Unsubscribe/stop closes it.
        await pipelines["member-b"].stop_track()
        assert pipelines["member-b"].face_tracker is None
        assert FakeTracker.instances[1].closed

        await service.close()
        assert all(tracker.closed for tracker in FakeTracker.instances)
        assert len(FakeTracker.instances) == 3

    asyncio.run(run())


def test_frames_use_the_stream_tracker_not_the_shared_mesh(monkeypatch):
    def shared_mesh(_frame):
        raise AssertionError("shared Face Mesh used for a monitored stream")

    monkeypatch.setattr(monitoring.cv_engine, "occlusion_frame_quality", lambda _f: True)
    monkeypatch.setattr(monitoring.cv_engine, "extract_landmarks_with_face_count", shared_mesh)
    monkeypatch.setattr(monitoring.cv_engine, "estimate_gaze", lambda _l: (0.0, 0.0))
    tracker = FakeTracker()
    frame = rtc.VideoFrame(32, 24, rtc.VideoBufferType.RGB24, bytes([120] * 32 * 24 * 3))

    result = monitoring.process_livekit_video_frame(
        frame, {}, {"status": "unavailable", "snapshot": None},
        1000.0, "t:1", "h1", False, tracker,
    )

    assert result["valid"] is True
    assert tracker.frames == 1


def test_real_tracker_processes_frames_and_refuses_after_close():
    tracker = cv_engine.FaceLandmarkTracker()
    frame = np.zeros((48, 64, 3), dtype=np.uint8)

    assert tracker.process(frame) == (None, 0)
    tracker.close()
    tracker.close()  # idempotent
    assert tracker.closed
    try:
        tracker.process(frame)
    except RuntimeError as exc:
        assert "closed" in str(exc)
    else:
        raise AssertionError("closed tracker processed a frame")
