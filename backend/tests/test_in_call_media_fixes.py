"""In-call fixes: GenConViT gate fallback and HIGH-layer re-requests, fast
face-swap re-checks from identity cues, occlusion prompts that a genuine
hand passes (and a static photo never does), and a clean encoder shutdown."""

import asyncio
import time
from concurrent.futures.process import BrokenProcessPool
from types import SimpleNamespace

import numpy as np
import pytest

import api.main as main
import livekit_monitoring as monitoring
import ml_signals
import rooms
import verification_fusion as fusion
from api.face_utils import FaceEncodingError
from tests.test_livekit_monitoring import _room_monitor_in_loop, _room_with_members
from tests.test_occlusion_challenges import _eye_hand, _face, _hand
from tests.test_trust_dashboard import _evidence, _fresh_pipeline
from validators.occlusionChallenge import OcclusionChallengeEvaluator


def _pipeline_run(body, member_setup=None):
    """Run body(pipeline, member) inside a loop with a fresh pipeline."""
    room_id = _room_with_members(("member-a", "Alice"))
    member = rooms.get_room(room_id)["members"]["member-a"]
    member["trust_evidence"] = _evidence(distance=0.30)
    if member_setup:
        member_setup(member)
    service = monitoring.LiveKitMonitoringService()

    async def run():
        pipeline = _fresh_pipeline(_room_monitor_in_loop(service, room_id), "member-a")
        try:
            return await body(pipeline, member)
        finally:
            await service.close()

    return asyncio.run(run())


# ── 1. GenConViT gate fallback and layer re-requests ───────────────────────

def _quality(face, sharpness=80.0, frame=(320, 180)):
    return monitoring.genconvit_gate({
        "frame": frame, "face": face, "sharpness": sharpness, "reason": None,
    })


def test_small_faces_are_sent_after_ten_seconds_without_a_frame(caplog):
    async def body(pipeline, _member):
        t0 = 1000.0
        pipeline.track_started_monotonic = t0
        small = _quality((79, 99))
        assert small["reason"] == "face_too_small"
        early = pipeline.genconvit_judge(small, t0 + 5.0)
        with caplog.at_level("INFO", logger=monitoring.logger.name):
            late = pipeline.genconvit_judge(small, t0 + 10.5)
        pipeline.note_genconvit_sent(t0 + 10.5)
        # Still in fallback for the next sample, although one was just sent.
        after = pipeline.genconvit_judge(small, t0 + 13.5)
        normal = pipeline.genconvit_judge(_quality((150, 180)), t0 + 16.5)
        tiny_again = pipeline.genconvit_judge(small, t0 + 17.0)
        return early, late, after, normal, tiny_again

    early, late, after, normal, tiny_again = _pipeline_run(body)
    assert early["ok"] is False
    assert late["ok"] is True and late["min_face_px"] == 64 and late["fallback"] == 1
    assert after["ok"] is True
    assert normal["ok"] is True and "fallback" not in normal
    # A frame passed the normal gate: the fallback ended.
    assert tiny_again["ok"] is False
    lines = [r.getMessage() for r in caplog.records
             if r.getMessage().startswith("GENCONVIT_FALLBACK") and "state=on" in r.getMessage()]
    assert len(lines) == 1
    assert "state=on stage=1" in lines[0] and "face=79x99" in lines[0]
    assert "min_face_px=64 upscale_to=224x224" in lines[0]


def test_the_score_is_never_empty_past_fifteen_seconds():
    async def body(pipeline, _member):
        t0 = 1000.0
        pipeline.track_started_monotonic = t0
        tiny_blurry = _quality((40, 50), sharpness=3.0)
        return (
            pipeline.genconvit_judge(tiny_blurry, t0 + 12.0),
            pipeline.genconvit_judge(tiny_blurry, t0 + 15.2),
        )

    at_12, at_15 = _pipeline_run(body)
    assert at_12["ok"] is False
    assert at_15["ok"] is True and at_15["fallback"] == 2


def test_small_crops_are_upscaled_to_the_model_input():
    torch = pytest.importorskip("torch")
    from deepfake.preprocessing import preprocess_face_crop

    crop = np.random.default_rng(1).integers(0, 255, (70, 64, 3), dtype=np.uint8)
    tensor = preprocess_face_crop(crop)
    assert isinstance(tensor, torch.Tensor)
    assert tuple(tensor.shape) == (1, 3, *monitoring.GENCONVIT_INPUT_SIZE)


def test_a_dropped_layer_is_requested_again(monkeypatch, caplog):
    requests = []
    monkeypatch.setattr(
        monitoring.livekit_media, "request_high_quality",
        lambda publication, width, height: requests.append((publication, width, height)) or True,
    )

    async def body(pipeline, _member):
        publication = object()
        pipeline.publication = publication
        pipeline.track_sid = "TR_cam"
        with caplog.at_level("INFO", logger=monitoring.logger.name):
            pipeline.note_delivered_size((1280, 720), 0.0, changed=True)
            pipeline.note_delivered_size((640, 360), 1.0, changed=True)
            pipeline.note_delivered_size((640, 360), 2.0)    # too soon
            pipeline.note_delivered_size((320, 180), 3.5, changed=True)
            pipeline.note_delivered_size((1280, 720), 9.0, changed=True)
            pipeline.note_delivered_size((1280, 720), 20.0)
        return publication

    publication = _pipeline_run(body)
    assert requests == [(publication, 1280, 720), (publication, 1280, 720)]
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("TRACK_LAYER_REQUEST")]
    assert "delivered=640x360 best=1280x720 requested=HIGH sent=True" in lines[0]
    assert "delivered=320x180" in lines[1]


# ── 2. Face swap: re-checks on identity cues ───────────────────────────────

def test_recheck_interval_default_and_env(monkeypatch):
    monkeypatch.delenv("DEEPSHIELD_FACE_RECHECK_INTERVAL_SECONDS", raising=False)
    monkeypatch.delenv("DEEPSHIELD_FACE_RECHECK_SECONDS", raising=False)
    assert monitoring._recheck_seconds() == 2.5
    monkeypatch.setenv("DEEPSHIELD_FACE_RECHECK_SECONDS", "4")
    assert monitoring._recheck_seconds() == 4.0
    monkeypatch.setenv("DEEPSHIELD_FACE_RECHECK_INTERVAL_SECONDS", "2")
    assert monitoring._recheck_seconds() == 2.0


def _cues(box, signature=None):
    return {"box": box, "signature": signature}


BOX = (100, 400, 400, 100)            # top, right, bottom, left (1000 px wide)
SIGNATURE = tuple(1.0 + 0.1 * i for i in range(10))


@pytest.mark.parametrize("frames, expected", [
    # A different face box (another person sat down) at 5 fps.
    ([(1, _cues(BOX)), (1, _cues((120, 900, 420, 600)))], "face_jump"),
    # Face gone for 0.6 s, then back.
    ([(1, _cues(BOX)), (0, None), (0, None), (0, None), (0, None), (1, _cues(BOX))], "reappeared"),
    # A second face appeared, then one face is left.
    ([(1, _cues(BOX)), (2, None), (1, _cues(BOX))], "face_count"),
])
def test_identity_cues_trigger_a_recheck(frames, expected):
    async def body(pipeline, _member):
        pipeline.enrolled_encoding = [0.0] * 128
        reasons = []
        for index, (count, cues) in enumerate(frames):
            reasons.append(pipeline.note_identity_cues(1000.0 + 0.2 * index, count, cues))
        return reasons, pipeline.face_recheck_reason(1000.0 + 0.2 * len(frames))

    reasons, due = _pipeline_run(body, lambda m: None)
    assert reasons[-1] == expected
    assert all(reason is None for reason in reasons[:-1])
    assert due == expected


def test_normal_head_movement_and_a_brief_dropout_do_not_trigger():
    async def body(pipeline, _member):
        seen = [pipeline.note_identity_cues(0.0, 1, _cues(BOX, SIGNATURE))]
        pipeline.checked_signature = SIGNATURE
        seen.append(pipeline.note_identity_cues(0.2, 1, _cues((105, 420, 405, 120), SIGNATURE)))
        seen.append(pipeline.note_identity_cues(0.4, 0, None))
        seen.append(pipeline.note_identity_cues(0.6, 1, _cues((105, 425, 405, 125), SIGNATURE)))
        seen.append(pipeline.note_identity_cues(0.8, None, None))   # poor lighting
        return seen

    assert _pipeline_run(body) == [None] * 5


def test_landmark_geometry_change_triggers_once():
    async def body(pipeline, _member):
        pipeline.note_identity_cues(0.0, 1, _cues(BOX, SIGNATURE))
        pipeline.checked_signature = SIGNATURE
        other = tuple(value * (1.25 if i % 2 else 0.85) for i, value in enumerate(SIGNATURE))
        return [
            pipeline.note_identity_cues(0.2, 1, _cues(BOX, other)),
            pipeline.note_identity_cues(0.4, 1, _cues(BOX, other)),
        ]

    assert _pipeline_run(body) == ["geometry", None]


def test_geometry_signature_ignores_scale_and_position():
    landmarks = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(478)]
    layout = {33: (0.40, 0.40), 263: (0.60, 0.40), 133: (0.46, 0.40), 362: (0.54, 0.40),
              1: (0.50, 0.52), 168: (0.50, 0.40), 10: (0.50, 0.25), 152: (0.50, 0.75),
              234: (0.32, 0.48), 454: (0.68, 0.48)}
    for index, (x, y) in layout.items():
        landmarks[index] = SimpleNamespace(x=x, y=y, z=0.0)
    moved = [SimpleNamespace(x=0.1 + p.x * 0.6, y=0.05 + p.y * 0.6, z=0.0) for p in landmarks]
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    first = monitoring._identity_cues(frame, landmarks)
    second = monitoring._identity_cues(frame, moved)
    assert first["signature"] is not None
    assert monitoring.geometry_change(first["signature"], second["signature"]) < 0.01


def test_a_stranger_goes_red_on_the_frame_that_raised_the_cue(monkeypatch, caplog):
    """Real user checked on the interval; one analysed frame later (0.2 s)
    a different face is in a different place. The re-check starts on that
    same frame, not 10 s later, and the badge is red as soon as dlib
    answers."""
    samples = iter([0.31, 0.7254])
    encoded = []

    def encoder(_frame, _box):
        encoded.append(time.monotonic())
        return [0.0] * 127 + [next(samples)]

    monkeypatch.setattr(monitoring, "FACE_ENCODER", encoder)
    monkeypatch.setattr(monitoring, "FACE_OCCLUSION_DETECTOR", lambda *_a: 0.0)
    monkeypatch.setattr(monitoring.cv_engine, "is_identity_frontal", lambda _l: True)
    monkeypatch.setattr(monitoring.cv_engine, "face_box", lambda *_a: (10, 50, 50, 10))
    frame = np.zeros((60, 60, 3), dtype=np.uint8)

    async def body(pipeline, member):
        member["identity_verification_status"] = "verified"
        pipeline.enrolled_encoding = [0.0] * 128
        t0 = time.monotonic()
        pipeline.note_identity_cues(t0, 1, _cues(BOX, SIGNATURE))
        assert pipeline.face_recheck_reason(t0) == "interval"
        await pipeline.start_face_recheck(t0, "interval", frame, [object()], SIGNATURE)
        assert pipeline.face_recheck_reason(t0 + 0.2) is None   # interval not due
        # The swap: next analysed frame.
        t1 = t0 + 0.2
        assert pipeline.note_identity_cues(t1, 1, _cues((150, 950, 450, 650))) == "face_jump"
        reason = pipeline.face_recheck_reason(t1)
        started = time.monotonic()
        with caplog.at_level("INFO", logger=monitoring.logger.name):
            await pipeline.start_face_recheck(t1, reason, frame, [object()])
        pipeline.last_assessed_monotonic = time.monotonic()
        fused = pipeline.verification()
        return reason, fused, pipeline.trust_dashboard(fused), time.monotonic() - started

    reason, fused, dashboard, elapsed = _pipeline_run(body)
    assert reason == "face_jump"
    assert fused["reason"] == fusion.REASON_FACE_MISMATCH
    assert dashboard["badge"] == fusion.RED
    assert dashboard["signals"]["face_match"]["score"] == 0.0
    assert elapsed < 2.0
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FACE_RECHECK")]
    line = lines[-1]
    assert "distance=0.7254" in line and "reason=mismatch" in line
    assert line.endswith("trigger=face_jump")


def test_cue_rechecks_are_rate_limited_but_stay_pending():
    async def body(pipeline, _member):
        pipeline.enrolled_encoding = [0.0] * 128
        pipeline.last_face_check_monotonic = 100.0
        pipeline.last_trigger_recheck_monotonic = 100.0
        pipeline.pending_face_trigger = ("face_jump", 100.3)
        return [
            pipeline.face_recheck_reason(100.5),
            pipeline.face_recheck_reason(101.1),
            pipeline.face_recheck_reason(100.3 + monitoring.FACE_TRIGGER_PENDING_SECONDS + 0.1),
        ]

    assert _pipeline_run(body) == [None, "face_jump", "interval"]


def test_no_face_recheck_while_a_check_runs_or_just_after(monkeypatch):
    async def body(pipeline, member):
        pipeline.enrolled_encoding = [0.0] * 128
        now_unix = time.time()
        rooms.start_check(member, "chk", "occlusion", now_unix, now_unix + 20)
        pipeline.pending_face_trigger = ("face_jump", time.monotonic() + 5.0)
        start = time.monotonic()
        pipeline.track_check_pause(start)        # the check opens the pause
        during = pipeline.face_recheck_reason(start)
        rooms.end_check(member)
        ended = start + 5.0
        pipeline.track_check_pause(ended)        # and its end closes it
        just_after = pipeline.face_recheck_reason(ended + 0.5)
        later = pipeline.face_recheck_reason(
            ended + monitoring.FACE_RECHECK_AFTER_CHECK_GRACE_SECONDS + 0.1
        )
        return during, just_after, later

    during, just_after, later = _pipeline_run(body)
    assert during is None and just_after is None
    assert later == "face_jump"


def test_an_occluded_face_is_never_encoded_and_the_cue_waits(monkeypatch, caplog):
    monkeypatch.setattr(monitoring, "FACE_OCCLUSION_DETECTOR", lambda *_a: 0.45)
    monkeypatch.setattr(
        monitoring, "FACE_ENCODER", lambda *_a: pytest.fail("an occluded face was encoded"),
    )
    monkeypatch.setattr(monitoring.cv_engine, "is_identity_frontal", lambda _l: True)
    monkeypatch.setattr(monitoring.cv_engine, "face_box", lambda *_a: (10, 50, 50, 10))
    frame = np.zeros((60, 60, 3), dtype=np.uint8)

    async def body(pipeline, member):
        pipeline.enrolled_encoding = [0.0] * 128
        now = time.monotonic()
        pipeline.pending_face_trigger = ("reappeared", now)
        with caplog.at_level("INFO", logger=monitoring.logger.name):
            await pipeline.start_face_recheck(now, "reappeared", frame, [object()])
        return pipeline.pending_face_trigger, member["trust_evidence"]["face_distance"]

    pending, distance = _pipeline_run(body)
    assert pending is not None and pending[0] == "reappeared"
    assert distance == 0.30           # the join distance is untouched
    (line,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FACE_RECHECK")]
    assert "status=occluded" in line and "hand_overlap=0.45" in line


# ── 3. Occlusion prompts ───────────────────────────────────────────────────

def test_a_hand_over_the_eye_passes_when_face_mesh_loses_the_face():
    """Live behaviour: Face Mesh drops the face under the hand. Those frames
    used to count as invalid and reset the run, so real users failed."""
    evaluator = OcclusionChallengeEvaluator("cover_left_eye")
    face = _face()
    for _ in range(3):
        evaluator.process_frame(face, [])
    for _ in range(4):
        evaluator.process_frame(None, [_eye_hand()])
    for _ in range(2):
        evaluator.process_frame(face, [])
    assert evaluator.finish()["status"] == "passed"
    assert "LLL" in evaluator.log_summary()["codes"]


def test_a_hand_over_the_mouth_with_the_wrist_out_of_frame_passes():
    # Fingers over the mouth, wrist and palm base below the frame edge.
    hand = [(0.40 + 0.03 * (i % 7), 0.64 + 0.06 * (i // 7), 0.0) for i in range(21)]
    hand[0] = (0.50, 1.15, 0.0)
    for index in (1, 5, 9, 13, 17):
        hand[index] = (hand[index][0], 1.05, 0.0)
    evaluator = OcclusionChallengeEvaluator("cover_mouth")
    face = _face()
    evaluator.process_frame(face, [])
    for _ in range(3):
        evaluator.process_frame(face, [hand])
    for _ in range(2):
        evaluator.process_frame(face, [])
    assert evaluator.finish()["status"] == "passed"


def test_one_dropped_frame_inside_the_cover_does_not_reset_it():
    evaluator = OcclusionChallengeEvaluator("cover_mouth")
    face = _face()
    mouth = _hand(0.40, 0.60, 0.63, 0.75)
    evaluator.process_frame(face, [])
    evaluator.process_frame(face, [mouth])
    evaluator.process_frame(face, [mouth], quality_ok=False)   # motion blur
    evaluator.process_frame(face, [mouth])
    evaluator.process_frame(face, [mouth])
    evaluator.process_frame(face, [])
    evaluator.process_frame(face, [])
    assert evaluator.finish()["status"] == "passed"


def test_a_static_photo_never_passes():
    photo = _face()
    evaluator = OcclusionChallengeEvaluator("cover_left_eye")
    for _ in range(80):
        evaluator.process_frame(photo, [])
    result = evaluator.finish()
    assert result["status"] == "failed"
    assert result["reason_code"] == "requested_action_not_verified"

    lost = OcclusionChallengeEvaluator("cover_mouth")
    for _ in range(3):
        lost.process_frame(photo, [])
    for _ in range(20):
        lost.process_frame(None, [])
    assert lost.finish()["status"] != "passed"


def test_face_lost_counts_only_with_a_hand_over_the_target_of_a_recent_clear_face():
    face = _face()
    # No clear face before: nothing to compare against.
    no_reference = OcclusionChallengeEvaluator("cover_left_eye")
    for _ in range(4):
        no_reference.process_frame(None, [_eye_hand()])
    assert no_reference.occlusion_frames == 0

    # A hand somewhere else (on the chin) while the face is lost.
    elsewhere = OcclusionChallengeEvaluator("cover_left_eye")
    elsewhere.process_frame(face, [])
    for _ in range(4):
        elsewhere.process_frame(None, [_hand(0.40, 0.60, 0.80, 0.95)])
    assert elsewhere.occlusion_frames == 0

    # The last clear face is too old.
    stale = OcclusionChallengeEvaluator("cover_left_eye")
    stale.process_frame(face, [])
    for _ in range(20):
        stale.process_frame(None, [])
    stale.process_frame(None, [_eye_hand()])
    assert stale.occlusion_frames == 0


def test_occlusion_attempt_is_logged_per_attempt(caplog):
    session = {"member_id": "member-log", "trust_evidence": {"liveness_outcomes": []},
               "tracker": main.EscalationTracker()}
    evaluator = OcclusionChallengeEvaluator("cover_left_eye")
    face = _face()
    evaluator.process_frame(face, [])
    for _ in range(3):
        evaluator.process_frame(None, [_eye_hand()])
    evaluator.process_frame(face, [])
    session["occlusion_challenge"] = {
        "challenge_id": "c1", "check_id": "chk1", "attempt": 1,
        "prompt": "cover_left_eye", "started_at": time.time() - 3, "evaluator": evaluator,
        "busy_frames": 2,
    }
    with caplog.at_level("INFO", logger="deepshield.liveness_action"):
        main._finish_occlusion_challenge(session)
    (line,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith("OCCLUSION_ATTEMPT")]
    assert "member=member-log check=chk1 attempt=1 prompt=cover_left_eye" in line
    assert "frames=5" in line and "covered_face_lost=3" in line
    assert "threshold=0.3" in line and "busy_frames=2" in line
    assert "codes=CLLLR" in line
    assert "overlaps=0.00," in line


# ── 4. Clean shutdown of the dlib encoder process ──────────────────────────

@pytest.fixture()
def subprocess_encoder(monkeypatch):
    monkeypatch.setenv("DEEPSHIELD_DLIB_SUBPROCESS", "true")
    monkeypatch.setattr(ml_signals, "_POOL", None)
    yield
    ml_signals._SHUTTING_DOWN.clear()
    ml_signals._POOL = None


def test_after_shutdown_no_encoder_process_is_started(subprocess_encoder, caplog):
    ml_signals.shutdown()
    with caplog.at_level("INFO", logger=ml_signals.logger.name):
        with pytest.raises(FaceEncodingError):
            ml_signals.compute_encoding_at(np.zeros((8, 8, 3), np.uint8), (0, 4, 4, 0))
    assert ml_signals._POOL is None
    assert not any("died" in r.getMessage() for r in caplog.records)


def test_a_pool_broken_during_shutdown_is_not_restarted(subprocess_encoder, caplog):
    created = []

    class Future:
        def result(self):
            ml_signals._SHUTTING_DOWN.set()   # Ctrl+C arrived meanwhile
            raise BrokenProcessPool("worker died")

    class Pool:
        def submit(self, *_a):
            return Future()

        def shutdown(self, **kwargs):
            created.append(kwargs)

    ml_signals._POOL = Pool()
    with caplog.at_level("INFO", logger=ml_signals.logger.name):
        with pytest.raises(FaceEncodingError):
            ml_signals.compute_encoding_at(np.zeros((8, 8, 3), np.uint8), (0, 4, 4, 0))
    assert not any("died" in r.getMessage() for r in caplog.records)
    assert ml_signals._POOL is not None and isinstance(ml_signals._POOL, Pool)


def test_shutdown_cancels_queued_encodings(subprocess_encoder):
    calls = []

    class Pool:
        def shutdown(self, **kwargs):
            calls.append(kwargs)

    ml_signals._POOL = Pool()
    ml_signals.shutdown()
    assert calls == [{"wait": False, "cancel_futures": True}]
    assert ml_signals.shutting_down()


def test_the_encoder_worker_ignores_ctrl_c(monkeypatch):
    import signal

    seen = []
    monkeypatch.setattr(signal, "signal", lambda sig, handler: seen.append((sig, handler)))
    ml_signals._warm_worker()
    assert (signal.SIGINT, signal.SIG_IGN) in seen


def test_the_frame_loop_rechecks_on_a_face_jump_and_turns_red(monkeypatch, caplog):
    """End to end through _consume_track: frame 1 is the enrolled user
    (interval re-check), from frame 2 a stranger sits elsewhere in the
    frame. The face_jump re-check runs from the loop, with no interval wait."""
    room_id = _room_with_members(("member-a", "Alice"))
    member = rooms.get_room(room_id)["members"]["member-a"]
    member["trust_evidence"] = _evidence(distance=0.30)
    service = monitoring.LiveKitMonitoringService()
    boxes = [BOX] + [(150, 950, 450, 650)] * 8

    class FakeVideoStream:
        def __init__(self, _track, **_kwargs):
            self.events = [
                SimpleNamespace(timestamp_us=100 * (i + 1),
                                frame=SimpleNamespace(data=bytes([i]), width=1280, height=720))
                for i in range(len(boxes))
            ]

        async def __anext__(self):
            if self.events:
                await asyncio.sleep(0.02)
                return self.events.pop(0)
            await asyncio.Event().wait()

        async def aclose(self):
            return None

    frames = iter(boxes)
    image = np.zeros((360, 640, 3), dtype=np.uint8)

    def fake_process(*_args, **_kwargs):
        return {
            "valid": True, "reason": None, "snapshot": {}, "risk": None,
            "measurements": {
                "ear": 0.3, "blink_frequency_per_minute": None, "mar": 0.1,
                "head_pose": {"yaw": 0.0, "pitch": 0.1, "roll": 0.0},
                "gaze": {"x": 0.0, "y": 0.0},
            },
            "deepfake_frame_bgr": None, "deepfake_landmarks": None, "deepfake_quality": None,
            "face_frame_bgr": image, "face_landmarks": [object()],
            "face_count": 1, "identity_cues": _cues(next(frames)),
        }

    samples = iter([0.31, 0.7254, 0.7254, 0.7254])
    monkeypatch.setattr(monitoring.rtc, "VideoStream", FakeVideoStream)
    monkeypatch.setattr(monitoring, "ANALYSIS_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr(monitoring, "process_livekit_video_frame", fake_process)
    monkeypatch.setattr(monitoring, "FACE_ENCODER", lambda *_a: [0.0] * 127 + [next(samples)])
    monkeypatch.setattr(monitoring, "FACE_OCCLUSION_DETECTOR", lambda *_a: 0.0)
    monkeypatch.setattr(monitoring.cv_engine, "is_identity_frontal", lambda _l: True)
    monkeypatch.setattr(monitoring.cv_engine, "face_box", lambda *_a: (10, 50, 50, 10))

    async def run():
        room_monitor = _room_monitor_in_loop(service, room_id)
        pipeline = _fresh_pipeline(room_monitor, "member-a")
        pipeline.enrolled_encoding = [0.0] * 128
        track = SimpleNamespace(sid="TR_cam", kind=None)
        pipeline.track, pipeline.track_sid = track, track.sid
        started = time.monotonic()
        with caplog.at_level("INFO", logger=monitoring.logger.name):
            pipeline.stream_task = room_monitor.spawn(pipeline._consume_track(track))
            while time.monotonic() - started < 3.0:
                await asyncio.sleep(0.02)
                if member["trust_evidence"]["face_distance"] >= 0.7:
                    break
        elapsed = time.monotonic() - started
        await pipeline.stop_track()
        await service.close()
        return elapsed

    elapsed = asyncio.run(run())
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FACE_RECHECK")]
    assert lines[0].endswith("trigger=interval")
    assert any(line.endswith("trigger=face_jump") and "reason=mismatch" in line for line in lines)
    assert member["trust_evidence"]["face_distance"] == pytest.approx(0.7254)
    assert elapsed < 2.0
