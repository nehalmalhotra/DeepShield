import asyncio
from collections import namedtuple
from types import SimpleNamespace

import numpy as np
import pytest
from livekit import rtc

import livekit_monitoring as monitoring
import rooms
import sessions


Point = namedtuple("Point", "x y z")


def _landmarks(eye_opening=0.04):
    points = [Point(0.5, 0.5, 0.0) for _ in range(478)]
    for index, x, y in (
        (234, 0.2, 0.5), (454, 0.8, 0.5),
        (10, 0.5, 0.25), (152, 0.5, 0.75),
        (1, 0.5, 0.5),
        (61, 0.4, 0.6), (291, 0.6, 0.6),
        (13, 0.5, 0.60), (14, 0.5, 0.64),
    ):
        points[index] = Point(x, y, 0.0)
    half = eye_opening / 2
    for index, x, y in (
        (33, 0.30, 0.4), (133, 0.40, 0.4),
        (160, 0.33, 0.4 - half), (158, 0.37, 0.4 - half),
        (153, 0.37, 0.4 + half), (144, 0.33, 0.4 + half),
        (362, 0.60, 0.4), (263, 0.70, 0.4),
        (385, 0.63, 0.4 - half), (387, 0.67, 0.4 - half),
        (373, 0.67, 0.4 + half), (380, 0.63, 0.4 + half),
    ):
        points[index] = Point(x, y, 0.0)
    return points


def _room_with_members(*members):
    rooms.ROOMS.clear()
    rooms._MEMBER_ROOMS.clear()
    room_id = rooms.create_room()
    for identity, name in members:
        rooms.join_room(
            room_id,
            identity,
            f"9{len(identity):09d}",
            name,
            identity_verification_status="verified",
            gaze_verification_status="passed",
        )
    return room_id


def _room_monitor_in_loop(service, room_id):
    monitor = monitoring.RoomMonitor(service, room_id)
    monitor.loop = asyncio.get_running_loop()
    service.monitors[room_id] = monitor
    return monitor


def _fake_track(sid):
    return SimpleNamespace(sid=sid, kind=rtc.TrackKind.KIND_VIDEO)


def _fake_publication(sid, track=None):
    subscribed_values = []
    return SimpleNamespace(
        sid=sid,
        kind=rtc.TrackKind.KIND_VIDEO,
        source=rtc.TrackSource.SOURCE_CAMERA,
        track=track,
        subscribed_values=subscribed_values,
        set_subscribed=subscribed_values.append,
    )


def _install_fake_track_lifecycle(monkeypatch, started, stopped):
    async def start_track(self, track):
        if self.track_sid == track.sid and self.track is not None:
            return
        await self.stop_track()
        self.track = track
        self.track_sid = track.sid
        self.video_track_status = "subscribed"
        started[self.identity].append(track.sid)
        await self.room_monitor.service.publish(self.summary())

    async def stop_track(self):
        if self.track_sid is not None:
            stopped[self.identity] += 1
        self.track = None
        self.track_sid = None

    monkeypatch.setattr(monitoring.ParticipantPipeline, "start_track", start_track)
    monkeypatch.setattr(monitoring.ParticipantPipeline, "stop_track", stop_track)


def test_two_remote_participants_subscribe_to_independent_attributed_pipelines(monkeypatch):
    room_id = _room_with_members(("member-a", "Alice"), ("member-b", "Bob"))
    service = monitoring.LiveKitMonitoringService()
    started = {"member-a": [], "member-b": []}
    stopped = {"member-a": 0, "member-b": 0}
    _install_fake_track_lifecycle(monkeypatch, started, stopped)
    monkeypatch.setattr(
        monitoring.users_collection,
        "find_one",
        lambda query: (
            {"behavioral_profile": {"status": "provisional"}}
            if query["member_id"] == "member-a"
            else None
        ),
    )

    async def run():
        room_monitor = _room_monitor_in_loop(service, room_id)
        publications = {}
        for identity in ("member-a", "member-b"):
            track = _fake_track(f"track-{identity}")
            publication = _fake_publication(track.sid, track)
            participant = SimpleNamespace(
                identity=identity,
                track_publications={publication.sid: publication},
            )
            publications[identity] = (publication, participant)
            await room_monitor._on_track_published(publication, participant)
            assert publication.subscribed_values == [True]
            await room_monitor._on_track_subscribed(track, publication, participant)

        assert room_monitor.requested_publications == {
            "member-a": "track-member-a",
            "member-b": "track-member-b",
        }
        assert started == {
            "member-a": ["track-member-a"],
            "member-b": ["track-member-b"],
        }
        assert room_monitor.pipelines["member-a"].behavioral_state is not (
            room_monitor.pipelines["member-b"].behavioral_state
        )
        assert room_monitor.pipelines["member-a"].baseline_status == "provisional"
        assert room_monitor.pipelines["member-b"].baseline_status == "missing"
        summaries = service.snapshot(room_id)
        assert {
            (item["participant_identity"], item["room_id"], item["video_track_status"])
            for item in summaries
        } == {
            ("member-a", room_id, "subscribed"),
            ("member-b", room_id, "subscribed"),
        }
        await service.close()

    asyncio.run(run())
    assert stopped == {"member-a": 1, "member-b": 1}


def test_track_replacement_unsubscribe_mute_unmute_and_departure_cleanup(monkeypatch):
    room_id = _room_with_members(("member-a", "Alice"))
    service = monitoring.LiveKitMonitoringService()
    started = {"member-a": []}
    stopped = {"member-a": 0}
    _install_fake_track_lifecycle(monkeypatch, started, stopped)
    monkeypatch.setattr(monitoring.users_collection, "find_one", lambda _query: None)

    async def run():
        room_monitor = _room_monitor_in_loop(service, room_id)
        participant = SimpleNamespace(identity="member-a", track_publications={})
        old_track = _fake_track("track-old")
        old_publication = _fake_publication(old_track.sid, old_track)
        await room_monitor._on_track_published(old_publication, participant)
        await room_monitor._on_track_subscribed(old_track, old_publication, participant)

        new_track = _fake_track("track-new")
        new_publication = _fake_publication(new_track.sid, new_track)
        await room_monitor._on_track_published(new_publication, participant)
        await room_monitor._on_track_subscribed(new_track, new_publication, participant)
        assert room_monitor.active_track_sids["member-a"] == "track-new"
        assert started["member-a"] == ["track-old", "track-new"]

        await room_monitor._on_track_unsubscribed(old_publication, participant)
        assert room_monitor.active_track_sids["member-a"] == "track-new"

        await room_monitor._on_track_muted(new_publication, participant)
        assert room_monitor.pipelines["member-a"].video_track_status == "muted"
        await room_monitor._on_track_unmuted(new_publication, participant)
        assert room_monitor.pipelines["member-a"].video_track_status == "subscribed"

        await room_monitor._on_track_unsubscribed(new_publication, participant)
        assert "member-a" not in room_monitor.active_track_sids
        assert room_monitor.pipelines["member-a"].video_track_status == "unsubscribed"

        await room_monitor._on_track_subscribed(new_track, new_publication, participant)
        await room_monitor._on_participant_disconnected(participant)
        assert "member-a" not in room_monitor.pipelines
        assert "member-a" not in room_monitor.requested_publications
        await service.close()

    asyncio.run(run())
    assert stopped["member-a"] >= 4


def test_worker_shutdown_stops_each_pipeline(monkeypatch):
    room_id = _room_with_members(("member-a", "Alice"))
    service = monitoring.LiveKitMonitoringService()
    started = {"member-a": []}
    stopped = {"member-a": 0}
    _install_fake_track_lifecycle(monkeypatch, started, stopped)
    monkeypatch.setattr(monitoring.users_collection, "find_one", lambda _query: None)

    async def run():
        room_monitor = _room_monitor_in_loop(service, room_id)
        track = _fake_track("track-a")
        publication = _fake_publication(track.sid, track)
        participant = SimpleNamespace(identity="member-a", track_publications={})
        await room_monitor._on_track_subscribed(track, publication, participant)
        await service.stop_room(room_id)
        assert room_id not in service.monitors
        assert room_monitor.pipelines["member-a"].video_track_status == "monitor_stopped"

    asyncio.run(run())
    assert stopped["member-a"] == 1


def test_worker_reconnect_resubscribes_existing_participant_track(monkeypatch):
    room_id = _room_with_members(("member-a", "Alice"))
    service = monitoring.LiveKitMonitoringService()
    started = {"member-a": []}
    stopped = {"member-a": 0}
    _install_fake_track_lifecycle(monkeypatch, started, stopped)
    monkeypatch.setattr(monitoring.users_collection, "find_one", lambda _query: None)

    async def run():
        room_monitor = _room_monitor_in_loop(service, room_id)
        track = _fake_track("track-a")
        publication = _fake_publication(track.sid, track)
        participant = SimpleNamespace(
            identity="member-a",
            track_publications={publication.sid: publication},
        )
        room_monitor.room = SimpleNamespace(
            remote_participants={"member-a": participant},
        )

        await room_monitor._on_participant_connected(participant)
        await room_monitor._on_track_subscribed(track, publication, participant)
        pipeline = room_monitor.pipelines["member-a"]
        assert pipeline.track_sid == track.sid

        await room_monitor._on_reconnecting()
        assert pipeline.video_track_status == "reconnecting"
        assert pipeline.track is None
        assert room_monitor.active_track_sids == {}
        assert room_monitor.requested_publications == {}

        await room_monitor._on_reconnected()
        assert publication.subscribed_values == [True, True]
        assert room_monitor.requested_publications == {"member-a": "track-a"}
        await room_monitor._on_track_subscribed(track, publication, participant)
        assert pipeline.track_sid == track.sid
        assert started["member-a"] == ["track-a", "track-a"]
        await service.close()

    asyncio.run(run())
    assert stopped["member-a"] == 2


def test_track_consumer_rejects_stale_timestamps_and_duplicate_frame_content(monkeypatch):
    room_id = _room_with_members(("member-a", "Alice"))
    service = monitoring.LiveKitMonitoringService()
    track = _fake_track("track-a")
    frame_events = [
        SimpleNamespace(timestamp_us=100, frame=SimpleNamespace(data=b"first")),
        SimpleNamespace(timestamp_us=100, frame=SimpleNamespace(data=b"stale")),
        SimpleNamespace(timestamp_us=200, frame=SimpleNamespace(data=b"first")),
    ]
    processed_rejections = []
    processed_frames = []
    finished = asyncio.Event()

    class FakeVideoStream:
        def __init__(self, _track, **_kwargs):
            self.events = list(frame_events)

        async def __anext__(self):
            if self.events:
                return self.events.pop(0)
            await asyncio.Event().wait()

        async def aclose(self):
            return None

    original_rejected = monitoring._record_rejected_frame

    def record_rejected(*args):
        result = original_rejected(*args)
        processed_rejections.append(result)
        if len(processed_rejections) + len(processed_frames) >= 3:
            finished.set()
        return result

    def analyze(frame, state, _baseline, timestamp, frame_id, frame_hash, *_extra):
        observation = sessions.process_live_behavioral_frame(
            state,
            _landmarks(),
            timestamp,
            frame_id=frame_id,
            frame_hash=frame_hash,
        )
        processed_frames.append(frame.data)
        if len(processed_rejections) + len(processed_frames) >= 3:
            finished.set()
        valid = observation["frame_quality_status"] == "valid"
        return {
            "valid": valid,
            "reason": (
                "duplicate_frame_content"
                if observation["frame_quality_status"] == "duplicate"
                else None if valid else "invalid_behavioral_observation"
            ),
            "snapshot": sessions.snapshot_live_behavioral(state),
            "measurements": {"ear": observation["ear"]} if valid else None,
            "risk": None,
        }

    async def immediate_work(function, *args):
        return function(*args)

    monkeypatch.setattr(monitoring.rtc, "VideoStream", FakeVideoStream)
    monkeypatch.setattr(monitoring, "ANALYSIS_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr(monitoring, "run_bounded_frame_work", immediate_work)
    monkeypatch.setattr(monitoring, "_record_rejected_frame", record_rejected)
    monkeypatch.setattr(monitoring, "process_livekit_video_frame", analyze)
    monkeypatch.setattr(monitoring.users_collection, "find_one", lambda _query: None)

    async def run():
        room_monitor = _room_monitor_in_loop(service, room_id)
        member = rooms.get_room(room_id)["members"]["member-a"]
        pipeline = monitoring.ParticipantPipeline(
            room_monitor,
            "member-a",
            member,
            "missing",
            {"status": "unavailable"},
        )
        room_monitor.pipelines["member-a"] = pipeline
        pipeline.track = track
        pipeline.track_sid = track.sid
        pipeline.stream_task = room_monitor.spawn(pipeline._consume_track(track))
        await asyncio.wait_for(finished.wait(), timeout=2.0)
        await asyncio.sleep(0)
        assert pipeline.latest_signal_quality["reasons"] == [
            "duplicate_frame_content"
        ]
        assert pipeline.latest_signal_quality["duplicate_frames"] >= 2
        await pipeline.stop_track()
        await service.close()

    asyncio.run(run())


def test_actual_sdk_frame_runs_landmark_feature_and_established_baseline_path(monkeypatch):
    landmarks = _landmarks()
    monkeypatch.setattr(monitoring.cv_engine, "occlusion_frame_quality", lambda _frame: True)
    monkeypatch.setattr(
        monitoring.cv_engine,
        "extract_landmarks_with_face_count",
        lambda _frame: (landmarks, 1),
    )
    monkeypatch.setattr(monitoring.cv_engine, "estimate_gaze", lambda _face: (0.1, -0.2))
    comparison_calls = []
    monkeypatch.setattr(
        monitoring,
        "assess_live_behaviour",
        lambda baseline, live, quality, **kwargs: (
            comparison_calls.append((baseline, live, quality, kwargs))
            or {
                "status": "low_risk",
                "risk": 0.1,
                "coverage": 0.5,
                "reason_codes": [],
            }
        ),
    )
    baseline_snapshot = {
        "profile_version": 1,
        "baseline_version": 1,
        "features": {},
        "consistency": {},
    }
    profile = {"status": "established"}
    monkeypatch.setattr(
        monitoring,
        "load_established_behavioral_baseline",
        lambda _profile: {"status": "available", "snapshot": baseline_snapshot},
    )
    baseline_status, baseline_load = monitoring._profile_baseline(profile)
    assert baseline_status == "established"
    assert baseline_load["status"] == "available"
    baseline = monitoring._baseline_for_risk(baseline_load)

    frame = rtc.VideoFrame(
        16,
        16,
        rtc.VideoBufferType.RGB24,
        bytes([100, 120, 140] * 16 * 16),
    )
    state = {}
    result = monitoring.process_livekit_video_frame(
        frame,
        state,
        baseline_load,
        1000.0,
        "track-a:1",
        "hash-a",
    )

    assert result["valid"] is True
    assert result["measurements"]["ear"] is not None
    assert result["measurements"]["mar"] is not None
    assert result["measurements"]["gaze"] == {"x": 0.1, "y": -0.2}
    assert result["risk"]["status"] == "low_risk"
    assert comparison_calls[0][0] == baseline
    assert comparison_calls[0][2]["valid_frames"] == 1
    assert sessions.snapshot_live_behavioral(state)["quality"]["valid_frames"] == 1


def test_poor_quality_frame_skips_landmark_inference(monkeypatch):
    frame = rtc.VideoFrame(
        32,
        32,
        rtc.VideoBufferType.RGB24,
        bytes([0, 0, 0] * 32 * 32),
    )
    monkeypatch.setattr(
        monitoring.cv_engine,
        "extract_landmarks_with_face_count",
        lambda _frame: (_ for _ in ()).throw(
            AssertionError("poor lighting must be rejected before inference")
        ),
    )
    monkeypatch.setattr(monitoring.cv_engine, "occlusion_frame_quality", lambda _frame: False)

    result = monitoring.process_livekit_video_frame(
        frame, {}, {"status": "unavailable"}, 1000.0, "track:1", "hash",
    )

    assert result["valid"] is False
    assert result["reason"] == "poor_lighting"
    assert result["risk"] is None


def test_deepfake_crop_is_produced_only_for_a_valid_single_face(monkeypatch):
    frame = rtc.VideoFrame(
        32,
        32,
        rtc.VideoBufferType.RGB24,
        bytes([100, 120, 140] * 32 * 32),
    )
    monkeypatch.setattr(monitoring.cv_engine, "occlusion_frame_quality", lambda _frame: True)
    monkeypatch.setattr(
        monitoring.cv_engine,
        "extract_landmarks_with_face_count",
        lambda _frame: (_landmarks(), 1),
    )
    monkeypatch.setattr(monitoring.cv_engine, "estimate_gaze", lambda _face: (0.0, 0.0))

    result = monitoring.process_livekit_video_frame(
        frame,
        {},
        {"status": "unavailable"},
        1000.0,
        "track:1",
        "hash",
        True,
    )
    assert result["valid"] is True
    assert result["deepfake_frame_bgr"] is not None
    assert len(result["deepfake_landmarks"]) == 478

    monkeypatch.setattr(
        monitoring.cv_engine,
        "extract_landmarks_with_face_count",
        lambda _frame: (_landmarks(), 2),
    )
    multiple_faces = monitoring.process_livekit_video_frame(
        frame,
        {},
        {"status": "unavailable"},
        2000.0,
        "track:2",
        "hash-2",
        True,
    )
    assert multiple_faces["deepfake_frame_bgr"] is None
    assert multiple_faces["deepfake_landmarks"] is None


def test_actual_mediapipe_landmark_extractor_handles_a_decoded_frame():
    frame = np.random.default_rng(42).integers(
        0, 256, size=(96, 96, 3), dtype=np.uint8,
    )

    landmarks, face_count = monitoring.cv_engine.extract_landmarks_with_face_count(frame)

    assert face_count in {0, 1, 2}
    if face_count == 0:
        assert landmarks is None
    else:
        assert len(landmarks) == 478


def test_baseline_states_and_sanitized_room_events(monkeypatch):
    assert monitoring._profile_baseline(None)[0] == "missing"
    assert monitoring._profile_baseline({"status": "provisional"})[0] == "provisional"

    room_id = _room_with_members(("member-a", "Alice"), ("member-b", "Bob"))
    service = monitoring.LiveKitMonitoringService()

    async def run():
        room_monitor = _room_monitor_in_loop(service, room_id)
        summary = monitoring._empty_summary(
            room_id,
            "member-a",
            rooms.get_room(room_id)["members"]["member-a"],
            "waiting_for_video",
        )
        summary["face_encoding"] = [0.1] * 128
        summary["raw_video"] = "not allowed"
        summary["visual_deepfake_detection"].update({
            "raw_logits": [-0.1, 0.2],
            "probability": 0.9,
            "verdict": "REAL",
            "source_path": "private/model/path",
        })
        await service.publish(summary)

        safe = room_monitor.latest["member-a"]
        assert "face_encoding" not in safe
        assert "raw_video" not in safe
        assert safe["visual_deepfake_detection_status"] == "unavailable"
        assert safe["visual_deepfake_detection"]["status"] == "UNAVAILABLE"
        assert "raw_logits" not in safe["visual_deepfake_detection"]
        assert "probability" not in safe["visual_deepfake_detection"]
        assert "verdict" not in safe["visual_deepfake_detection"]
        assert "source_path" not in safe["visual_deepfake_detection"]

        wrong_room = {**summary, "room_id": "other-room"}
        await service.publish(wrong_room)
        assert room_monitor.latest["member-a"]["room_id"] == room_id
        assert "member-b" not in room_monitor.latest
        await service.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "profile, expected",
    [
        (None, "missing"),
        ({"status": "provisional"}, "provisional"),
    ],
)
def test_missing_and_provisional_baselines_are_not_established(profile, expected):
    status, loaded = monitoring._profile_baseline(profile)

    assert status == expected
    assert loaded["status"] != "available"


def test_analysis_failure_is_logged_and_reported_as_unavailable(monkeypatch, caplog):
    room_id = _room_with_members(("member-a", "Alice"))
    service = monitoring.LiveKitMonitoringService()
    track = _fake_track("track-a")
    frame_event = SimpleNamespace(
        timestamp_us=100,
        frame=SimpleNamespace(data=b"frame"),
    )
    processed = asyncio.Event()

    class FakeVideoStream:
        def __init__(self, _track, **_kwargs):
            self.sent = False

        async def __anext__(self):
            if not self.sent:
                self.sent = True
                return frame_event
            await asyncio.Event().wait()

        async def aclose(self):
            return None

    def fail_analysis(*_args):
        raise RuntimeError("inference unavailable")

    async def immediate_work(function, *args):
        return function(*args)

    monkeypatch.setattr(monitoring.rtc, "VideoStream", FakeVideoStream)
    monkeypatch.setattr(monitoring, "ANALYSIS_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr(monitoring, "run_bounded_frame_work", immediate_work)
    monkeypatch.setattr(monitoring, "process_livekit_video_frame", fail_analysis)
    monkeypatch.setattr(monitoring.users_collection, "find_one", lambda _query: None)

    async def run():
        room_monitor = _room_monitor_in_loop(service, room_id)
        member = rooms.get_room(room_id)["members"]["member-a"]
        pipeline = monitoring.ParticipantPipeline(
            room_monitor,
            "member-a",
            member,
            "missing",
            {"status": "unavailable"},
        )
        room_monitor.pipelines["member-a"] = pipeline
        original_publish = service.publish

        async def publish_and_signal(summary):
            await original_publish(summary)
            if summary["video_track_status"] == "analysis_unavailable":
                processed.set()

        service.publish = publish_and_signal
        pipeline.track = track
        pipeline.track_sid = track.sid
        pipeline.stream_task = room_monitor.spawn(pipeline._consume_track(track))
        await asyncio.wait_for(processed.wait(), timeout=2.0)

        summary = pipeline.summary()
        assert summary["video_track_status"] == "analysis_unavailable"
        assert summary["signal_quality"]["status"] == "unavailable"
        assert summary["behavioral_risk"]["status"] == "insufficient"
        assert summary["behavioral_risk"]["value"] is None
        await pipeline.stop_track()
        await service.close()

    asyncio.run(run())
    assert "LiveKit frame analysis failed" in caplog.text


def test_monitor_bot_token_is_hidden_and_cannot_publish(monkeypatch):
    import jwt

    monkeypatch.setattr(
        monitoring,
        "settings",
        SimpleNamespace(
            livekit_url="ws://127.0.0.1:7880",
            livekit_api_key="devkey",
            livekit_api_secret="a" * 32,
        ),
    )
    service = monitoring.LiveKitMonitoringService()
    identity = f"{monitoring.MONITOR_IDENTITY_PREFIX}ROOM42"

    claims = jwt.decode(
        service.worker_token("ROOM42", identity),
        options={"verify_signature": False},
        algorithms=["HS256"],
    )
    grants = claims["video"]

    assert claims["sub"] == identity
    assert grants["room"] == "ROOM42"
    assert grants["roomJoin"] is True
    assert grants["hidden"] is True
    assert grants.get("canPublish", False) is False
    assert grants.get("canPublishData", False) is False
    assert grants["canSubscribe"] is True
    asyncio.run(service.close())
