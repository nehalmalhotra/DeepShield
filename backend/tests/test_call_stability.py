"""In-call stability: GenConViT input gate and median, held signals and
verdicts through data gaps, dashboard smoothing and badge hysteresis, and
the LiveKit receive-side helpers."""

import asyncio
import logging
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import livekit_media
import livekit_monitoring as monitoring
import rooms
import verification_fusion as fusion
from deepfake.worker import (
    INSUFFICIENT_DATA,
    DeepfakeInferenceWorker,
    DeepfakeWorkerSettings,
    _Observation,
)


# ── badge hysteresis ───────────────────────────────────────────────────────

def _verified(score):
    return {"status": fusion.VERIFIED, "reason": fusion.REASON_SCORE_PASSED, "score": score}


def test_green_starts_at_the_threshold_and_holds_just_below_it():
    green_min = fusion.BADGE_GREEN_MIN
    margin = fusion.BADGE_GREEN_HYSTERESIS
    assert fusion.badge_for(_verified(green_min)) == fusion.GREEN
    assert fusion.badge_for(_verified(green_min - 0.01)) == fusion.YELLOW
    # Once green, a dip inside the margin keeps it green...
    assert fusion.badge_for(_verified(green_min - margin + 0.005), previous=fusion.GREEN) == fusion.GREEN
    # ...a real drop does not.
    assert fusion.badge_for(_verified(green_min - margin - 0.005), previous=fusion.GREEN) == fusion.YELLOW
    # Hysteresis never overrides a failure.
    failed = {"status": fusion.UNVERIFIED, "reason": fusion.REASON_LIVENESS_FAILED, "score": None}
    assert fusion.badge_for(failed, previous=fusion.GREEN) == fusion.RED


# ── GenConViT: median of recent scores and per-sample log ──────────────────

def _worker():
    worker = DeepfakeInferenceWorker(
        settings=DeepfakeWorkerSettings(
            enabled=False, minimum_observations=3, observation_window_size=5,
        ),
        inference_service=SimpleNamespace(config=SimpleNamespace(device="cpu")),
    )
    worker.register_track("room", "a", "track-a")
    worker._model_ready = True
    worker._global_status = INSUFFICIENT_DATA
    return worker


def _logits(real_share):
    # (fake, real) logits with this softmax share of REAL.
    return (0.0, float(np.log(real_share / (1.0 - real_share))))


def test_genconvit_uses_the_median_so_one_bad_frame_does_not_drag_a_real_user_down():
    worker = _worker()
    state = worker._states[("room", "a")]
    for index, share in enumerate([0.9, 0.05, 0.88, 0.92, 0.91]):
        state.observations.append(
            _Observation(_logits(share), f"t{index}", time.monotonic(), "track-a")
        )
    assert worker.advisory_consistency("room", "a") == pytest.approx(0.90, abs=1e-6)
    asyncio.run(worker.close())


def test_a_fake_that_reads_low_on_most_frames_stays_low():
    worker = _worker()
    state = worker._states[("room", "a")]
    for index, share in enumerate([0.1, 0.2, 0.9, 0.15, 0.12]):
        state.observations.append(
            _Observation(_logits(share), f"t{index}", time.monotonic(), "track-a")
        )
    assert worker.advisory_consistency("room", "a") == pytest.approx(0.15, abs=1e-6)
    asyncio.run(worker.close())


def test_every_genconvit_score_is_logged_with_its_input(caplog):
    from deepfake.worker import _InferenceJob

    worker = _worker()
    state = worker._states[("room", "a")]
    state.observations.append(_Observation(_logits(0.8), "t0", time.monotonic(), "track-a"))
    job = _InferenceJob(
        room_id="room", participant_identity="a", track_sid="track-a", frame_id="f",
        enqueued_monotonic=time.monotonic(), observed_at="t0", face_crop_rgb=None,
        quality={"frame": (1280, 720), "face": (300, 340), "sharpness": 87.25,
                 "skipped_before": 2},
    )
    with caplog.at_level(logging.INFO, logger="deepfake.worker"):
        worker._log_score(job, state)
    (line,) = [r.getMessage() for r in caplog.records if "GENCONVIT_SCORE" in r.getMessage()]
    assert "participant=a real_share=0.800 median=0.800 observations=1" in line
    assert "frame=1280x720 face=300x340 sharpness=87.2" in line or "sharpness=87.3" in line
    assert "skipped_before=2" in line
    asyncio.run(worker.close())


# ── GenConViT input gate ───────────────────────────────────────────────────

def _face_landmarks(left=0.3, top=0.2, right=0.7, bottom=0.8):
    return [SimpleNamespace(x=x, y=y) for x in (left, right) for y in (top, bottom)]


def _textured(width, height):
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, (height, width, 3), dtype=np.uint8)


def test_a_sharp_large_face_passes_the_gate():
    quality = monitoring.deepfake_frame_quality(_textured(640, 480), _face_landmarks())
    assert quality["ok"] is True and quality["reason"] is None
    assert quality["frame"] == (640, 480)
    assert min(quality["face"]) >= monitoring.GENCONVIT_MIN_FACE_PX
    assert quality["sharpness"] > monitoring.GENCONVIT_MIN_SHARPNESS


def test_a_blurry_face_is_skipped():
    blurred = cv2.GaussianBlur(_textured(640, 480), (0, 0), 12)
    quality = monitoring.deepfake_frame_quality(blurred, _face_landmarks())
    assert quality["ok"] is False and quality["reason"] == "blurry"


def test_a_small_face_is_skipped():
    quality = monitoring.deepfake_frame_quality(
        _textured(640, 480), _face_landmarks(0.45, 0.45, 0.52, 0.55)
    )
    assert quality["ok"] is False and quality["reason"] == "face_too_small"


def test_sharpness_does_not_depend_on_the_delivered_resolution():
    small = _textured(320, 240)
    large = cv2.resize(small, (1280, 960), interpolation=cv2.INTER_NEAREST)
    a = monitoring.deepfake_frame_quality(small, _face_landmarks())["sharpness"]
    b = monitoring.deepfake_frame_quality(large, _face_landmarks())["sharpness"]
    assert b == pytest.approx(a, rel=0.5)


# ── held signals in the pipeline ───────────────────────────────────────────

def _room_with_member():
    room_id = rooms.create_room()
    room = rooms.get_room(room_id)
    room["members"]["member-a"] = {
        "member_id": "member-a", "name": "Alice", "identity_verification_status": "verified",
        "trust_evidence": {"face_distance": 0.2, "face_threshold": 0.6,
                           "liveness_outcomes": [1.0]},
    }
    return room_id


def test_a_missing_genconvit_value_is_held_then_dropped(monkeypatch):
    room_id = _room_with_member()
    service = monitoring.LiveKitMonitoringService()
    values = iter([0.8, None, None])
    monkeypatch.setattr(
        service.deepfake_worker, "advisory_consistency", lambda *_a: next(values)
    )

    async def run():
        monitor = monitoring.RoomMonitor(service, room_id)
        pipeline = monitoring.ParticipantPipeline(
            monitor, "member-a", rooms.get_room(room_id)["members"]["member-a"],
            "established", {"status": "available", "snapshot": None, "reason_codes": []},
        )
        pipeline.track_started_monotonic = time.monotonic() - 20
        first = pipeline.verification()["signals"]["genconvit"]["value"]
        held = pipeline.verification()["signals"]["genconvit"]["value"]
        value, _at = pipeline.held_signals["genconvit"]
        pipeline.held_signals["genconvit"] = (
            value, time.monotonic() - monitoring.SIGNAL_HOLD_SECONDS - 1
        )
        dropped = pipeline.verification()["signals"]["genconvit"]["value"]
        await service.close()
        return first, held, dropped

    first, held, dropped = asyncio.run(run())
    assert first == pytest.approx(0.8)
    assert held == pytest.approx(0.8)
    assert dropped is None
    rooms.ROOMS.pop(room_id, None)


def test_dashboard_scores_are_smoothed_for_display():
    pipeline = SimpleNamespace(dashboard_ema={})
    smooth = monitoring.ParticipantPipeline._smooth_dashboard
    first = smooth(pipeline, {"overall": 0.9, "signals": {"face_match": {"score": 1.0}}})
    second = smooth(pipeline, {"overall": 0.5, "signals": {"face_match": {"score": 0.0}}})
    assert first["overall"] == 0.9
    assert second["overall"] == pytest.approx(0.78)  # 0.9 + 0.3 * (0.5 - 0.9)
    assert second["signals"]["face_match"]["score"] == pytest.approx(0.7)
    gone = smooth(pipeline, {"overall": None, "signals": {"face_match": {"score": None}}})
    assert gone["overall"] is None
    restarted = smooth(pipeline, {"overall": 0.4, "signals": {"face_match": {"score": 0.4}}})
    assert restarted["overall"] == 0.4


def test_publish_interval_is_two_seconds():
    assert monitoring.SUMMARY_PUBLISH_INTERVAL_SECONDS == 2.0
    assert monitoring.TRUST_DASHBOARD_MIN_INTERVAL_SECONDS == 2.0
    assert monitoring.DASHBOARD_SCORE_EMA_ALPHA == pytest.approx(0.3)


# ── LiveKit receive side ───────────────────────────────────────────────────

def test_native_drop_warnings_become_a_periodic_count(caplog):
    counter = livekit_media.NativeDropCounter()
    record = logging.LogRecord(
        "livekit", logging.WARNING, __file__, 1,
        "livekit_ffi::server::video_stream:120:x - native video stream queue overflow; dropped 250 frames",
        None, None,
    )
    other = logging.LogRecord("livekit", logging.WARNING, __file__, 1, "something else", None, None)
    assert counter.filter(other) is True
    assert counter.filter(record) is False
    assert counter.total == 250
    counter._window_started -= counter.SUMMARY_SECONDS
    with caplog.at_level(logging.INFO, logger="deepshield.livekit_media"):
        assert counter.filter(record) is False
    assert counter.total == 500
    assert any("LIVEKIT_NATIVE_DROPS last_30s=500 total=500" in r.getMessage()
               for r in caplog.records)


def test_high_quality_request_needs_a_real_publication():
    assert livekit_media.request_high_quality(SimpleNamespace()) is False


def test_patched_video_streams_are_still_used(monkeypatch):
    created = []

    class Fake:
        def __init__(self, track, **kwargs):
            created.append(kwargs)

    monkeypatch.setattr(monitoring.rtc, "VideoStream", Fake)
    stream = livekit_media.open_video_stream(object())
    assert isinstance(stream, Fake)
    assert created[0]["capacity"] == 1


def test_latest_frame_stream_hands_out_only_the_newest_frame(monkeypatch):
    disposed, copied = [], []

    class Handle:
        def __init__(self, handle_id):
            self.handle_id = handle_id

        def dispose(self):
            disposed.append(self.handle_id)

    monkeypatch.setattr(livekit_media, "FfiHandle", Handle)
    monkeypatch.setattr(
        livekit_media._VideoFrame, "_from_owned_info",
        staticmethod(lambda info: copied.append(info.handle.id) or f"frame-{info.handle.id}"),
    )

    def event(handle_id, ts):
        received = SimpleNamespace(
            buffer=SimpleNamespace(handle=SimpleNamespace(id=handle_id)),
            timestamp_us=ts, rotation=0,
        )
        video_event = SimpleNamespace(
            HasField=lambda name: name == "frame_received", frame_received=received,
        )
        return SimpleNamespace(video_stream_event=video_event)

    eos = SimpleNamespace(video_stream_event=SimpleNamespace(HasField=lambda name: name == "eos"))

    async def run():
        events = asyncio.Queue()
        for item in (event(1, 10), event(2, 20), event(3, 30)):
            events.put_nowait(item)

        class FfiQueue:
            async def wait_for(self, _predicate):
                return await events.get()

        stream = livekit_media.LatestFrameVideoStream.__new__(livekit_media.LatestFrameVideoStream)
        stream._latest_info = stream._latest_meta = None
        stream._latest_event = asyncio.Event()
        stream._eos = False
        stream.dropped = stream.delivered = 0
        stream._ffi_queue = FfiQueue()
        monkeypatch.setattr(
            livekit_media, "FfiClient",
            SimpleNamespace(instance=SimpleNamespace(queue=SimpleNamespace(unsubscribe=lambda _q: None))),
        )
        stream._task = asyncio.ensure_future(stream._run())
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        frame = await stream.__anext__()
        events.put_nowait(eos)
        await stream._task
        with pytest.raises(StopAsyncIteration):
            await stream.__anext__()
        return stream, frame

    stream, frame = asyncio.run(run())
    assert frame.frame == "frame-3" and frame.timestamp_us == 30
    assert disposed == [1, 2]       # superseded buffers released...
    assert copied == [3]            # ...and never copied
    assert stream.dropped == 2 and stream.delivered == 1
