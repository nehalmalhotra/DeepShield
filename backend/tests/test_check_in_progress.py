"""Check in progress (step 3): per-participant check state kept on the
server only (nothing about a check reaches the other members), and the
LiveKit monitor holding the last result and skipping frames while a check
runs."""
import asyncio
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import api.main as main
import livekit_monitoring as monitoring
import rooms
import verification_fusion as fusion
from tests.test_livekit_monitoring import (
    _fake_track,
    _room_monitor_in_loop,
    _room_with_members,
)


@pytest.fixture(autouse=True)
def clean_state():
    main.CALL_TOKENS.clear()
    rooms.ROOMS.clear()
    rooms._MEMBER_ROOMS.clear()
    yield
    main.CALL_TOKENS.clear()
    rooms.ROOMS.clear()
    rooms._MEMBER_ROOMS.clear()


class _Socket:
    def __init__(self):
        self.sent = []

    async def send_json(self, message):
        self.sent.append(message)


def _session(member_id, **extra):
    return {
        "phone": "9876543210", "member_id": member_id, "name": member_id,
        "identity_verification_status": "verified", "gaze_verification_status": "passed",
        "room_id": None, "tracker": main.EscalationTracker(),
        "challenge_prompt": None, "challenge_started_at": None, "occlusion_challenge": None,
        "revoked": False, "created": main.time.time(),
        "trust_evidence": main._new_trust_evidence(0.2, gaze_passed=True),
        **extra,
    }


def _room_of_two():
    """Sessions A and B in one room; B's member entry has a recording socket."""
    room_id = rooms.create_room()
    a, b = _session("member-a"), _session("member-b")
    for session in (a, b):
        main._join_room(session, room_id)
        session["room_id"] = room_id
    socket_b = _Socket()
    rooms.get_room(room_id)["members"]["member-b"]["ws"] = socket_b
    return room_id, a, b, socket_b


def _sync(session):
    asyncio.run(main._sync_check_state(session))


def _types(socket):
    return [message["type"] for message in socket.sent]


# ── room state, server-side only ───────────────────────────────────────────

CHECK_KEYS = {"check_in_progress", "check_id", "check_kind", "check_attempt",
              "check_started_at", "check_deadline_at"}


def _assert_nothing_reveals_a_check(message):
    """No check message type and no check field anywhere in a message."""
    assert not str(message.get("type", "")).startswith("check_"), message

    def walk(value):
        if isinstance(value, dict):
            assert not CHECK_KEYS & set(value), value
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(message)


def test_a_check_start_is_mirrored_on_the_member_and_sent_to_nobody(monkeypatch, caplog):
    monkeypatch.setattr(main, "_select_live_challenge_prompt", lambda _s: "blink_smile")
    room_id, a, _b, socket_b = _room_of_two()
    socket_a = _Socket()
    rooms.get_room(room_id)["members"]["member-a"]["ws"] = socket_a

    challenge = main._issue_live_challenge(a)
    with caplog.at_level("INFO", logger="deepshield"):
        _sync(a)

    member_a = rooms.get_room(room_id)["members"]["member-a"]
    assert member_a["check_in_progress"] is True
    assert member_a["check_id"] == challenge["check_id"] == a["check"]["check_id"]
    assert member_a["check_kind"] == "liveness"
    assert member_a["check_deadline_at"] == pytest.approx(
        a["challenge_started_at"] + main.CHALLENGE_TIMEOUT_SECONDS
    )
    assert socket_b.sent == [] and socket_a.sent == []
    assert any(
        "CHECK_STARTED" in r.getMessage() and challenge["check_id"] in r.getMessage()
        for r in caplog.records
    )
    assert not hasattr(main, "check_started_message")
    assert not hasattr(main, "check_ended_message")


def test_sync_is_idempotent(monkeypatch, caplog):
    monkeypatch.setattr(main, "_select_live_challenge_prompt", lambda _s: "blink_smile")
    _room_id, a, _b, socket_b = _room_of_two()
    main._issue_live_challenge(a)
    with caplog.at_level("INFO", logger="deepshield"):
        _sync(a)
        _sync(a)
        _sync(a)
    assert socket_b.sent == []
    assert sum("CHECK_STARTED" in r.getMessage() for r in caplog.records) == 1


@pytest.mark.parametrize("status, timed_out, outcome", [
    ("passed", False, "passed"),
    ("failed", False, "failed"),
    ("insufficient_camera_quality", False, "insufficient"),
    ("failed", True, "timed_out"),
    ("passed", True, "passed"),  # passed before the deadline, finished late
])
def test_occlusion_outcomes_end_the_check_without_telling_the_room(
    monkeypatch, caplog, status, timed_out, outcome,
):
    class Evaluator:
        def __init__(self, *_args, **_kwargs):
            pass

        def finish(self, timed_out=False):
            return {"status": status, "reason_code": "x"}

    monkeypatch.setattr(main, "_select_live_challenge_prompt", lambda _s: "cover_mouth")
    monkeypatch.setattr(main, "OcclusionChallengeEvaluator", Evaluator)
    room_id, a, _b, socket_b = _room_of_two()
    challenge = main._issue_live_challenge(a)
    a["check"]["attempt"] = main.CHECK_MAX_ATTEMPTS  # the outcome is final
    with caplog.at_level("INFO", logger="deepshield"):
        _sync(a)
        assert rooms.get_room(room_id)["members"]["member-a"]["check_kind"] == "occlusion"
        result = main._finish_occlusion_challenge(a, timed_out=timed_out)
        assert result["final"] is True
        _sync(a)

    assert socket_b.sent == []
    assert rooms.get_room(room_id)["members"]["member-a"]["check_in_progress"] is False
    ended = [r.getMessage() for r in caplog.records if "CHECK_ENDED" in r.getMessage()]
    assert len(ended) == 1
    assert f"check={challenge['check_id']} kind=occlusion outcome={outcome}" in ended[0]


def test_an_expired_facial_check_ends_as_timed_out(monkeypatch, caplog):
    monkeypatch.setattr(main, "_select_live_challenge_prompt", lambda _s: "blink_smile")
    room_id, a, _b, socket_b = _room_of_two()
    main._issue_live_challenge(a)
    a["check"]["attempt"] = main.CHECK_MAX_ATTEMPTS
    _sync(a)
    a["challenge_started_at"] -= main.CHALLENGE_TIMEOUT_SECONDS + 1
    assert main._expire_stale_challenge(a) == "timed_out"
    with caplog.at_level("INFO", logger="deepshield"):
        _sync(a)
    assert socket_b.sent == []
    assert rooms.get_room(room_id)["members"]["member-a"]["check_in_progress"] is False
    assert any("outcome=timed_out" in r.getMessage() for r in caplog.records)


def test_a_failed_first_attempt_keeps_the_check_and_restarts_it_as_attempt_two(monkeypatch):
    monkeypatch.setattr(main, "_select_live_challenge_prompt", lambda _s: "cover_left_eye")
    room_id, a, _b, socket_b = _room_of_two()
    first = main._issue_live_challenge(a)
    _sync(a)
    result = main._finish_occlusion_challenge(a)  # no frames: insufficient
    assert (result["final"], result["attempt"]) == (False, 1)
    _sync(a)
    member = rooms.get_room(room_id)["members"]["member-a"]
    assert member["check_in_progress"] is True     # still in progress
    assert main._challenge_due(a) is True          # attempt 2 at once

    second = main._issue_live_challenge(a)
    _sync(a)
    assert (second["check_id"], second["attempt"]) == (first["check_id"], 2)
    assert second["challenge_id"] != first["challenge_id"]
    # Another action and other words: never the other eye.
    assert main.OCCLUSION_ACTION_GROUPS[second["prompt"]] != "eye"
    assert second["instruction"] != first["instruction"]
    assert (member["check_id"], member["check_attempt"]) == (first["check_id"], 2)
    assert member["check_deadline_at"] == pytest.approx(
        a["occlusion_challenge"]["started_at"] + main.CHALLENGE_TIMEOUT_SECONDS
    )
    assert socket_b.sent == []
    # Nothing was recorded for the first attempt.
    assert a["trust_evidence"]["liveness_outcomes"] == [1.0]


def test_leaving_mid_check_cancels_it_silently(monkeypatch):
    monkeypatch.setattr(main, "_select_live_challenge_prompt", lambda _s: "blink_smile")
    room_id, a, _b, socket_b = _room_of_two()
    main.CALL_TOKENS["token-a"] = a
    main._issue_live_challenge(a)
    _sync(a)

    response = TestClient(main.app).post(
        f"/call/rooms/{room_id}/leave", headers={"Authorization": "Bearer token-a"},
    )

    assert response.status_code == 200
    for message in socket_b.sent:
        _assert_nothing_reveals_a_check(message)
    assert a["challenge_prompt"] is None


def test_room_snapshot_does_not_reveal_a_running_check(monkeypatch):
    monkeypatch.setattr(main, "_select_live_challenge_prompt", lambda _s: "blink_smile")
    room_id, a, _b, _socket_b = _room_of_two()
    main._issue_live_challenge(a)
    _sync(a)
    assert rooms.get_room(room_id)["members"]["member-a"]["check_in_progress"] is True
    for entry in rooms.snapshot(room_id):
        assert not CHECK_KEYS & set(entry)


def test_the_monitor_socket_never_tells_the_room_about_a_check(monkeypatch):
    monkeypatch.setenv("DEBUG_METRICS", "1")
    monkeypatch.setattr(main, "_select_live_challenge_prompt", lambda _s: "blink_smile")
    room_id, a, b, socket_b = _room_of_two()
    a["next_challenge_at"] = main.time.time()
    b["next_challenge_at"] = main.time.time() + 10_000
    main.CALL_TOKENS["token-a"] = a

    with TestClient(main.app).websocket_connect("/call/monitor?token=token-a") as ws:
        challenge = None
        for _ in range(6):
            message = ws.receive_json()
            assert message["type"] not in {"check_started", "check_ended"}
            if message["type"] == "challenge":
                challenge = message
                break
        assert challenge is not None and challenge["check_id"]
        assert rooms.get_room(room_id)["members"]["member-a"]["check_in_progress"] is True
        ws.send_json({"type": "challenge_response", "passed": True})
        assert ws.receive_json()["liveness_status"] == "passed"

    for message in socket_b.sent:
        _assert_nothing_reveals_a_check(message)
    assert rooms.get_room(room_id)["members"]["member-a"]["check_in_progress"] is False


# ── LiveKit monitor: hold, deadline cap, frame skip ────────────────────────

def _pipeline(room_monitor, identity="member-a"):
    member = rooms.get_room(room_monitor.room_id)["members"][identity]
    member["trust_evidence"] = {
        "face_distance": 0.12, "face_threshold": 0.6,
        "join_face_mismatch": False, "liveness_outcomes": [1.0],
    }
    pipeline = monitoring.ParticipantPipeline(
        room_monitor, identity, member, "established",
        {"status": "available", "snapshot": None, "reason_codes": []},
    )
    room_monitor.pipelines[identity] = pipeline
    now = monitoring.time.monotonic()
    pipeline.track_started_monotonic = now - 20.0
    pipeline.last_assessed_risk = {"status": "low_risk", "risk": 0.1}
    pipeline.last_assessed_monotonic = now
    pipeline.last_valid_monotonic = now
    return pipeline, member


def test_the_last_result_is_held_while_a_check_runs_then_released():
    room_id = _room_with_members(("member-a", "Alice"))
    service = monitoring.LiveKitMonitoringService()

    async def run():
        pipeline, member = _pipeline(_room_monitor_in_loop(service, room_id))
        before = pipeline.verification()
        assert before["status"] == "verified" and "check_in_progress" not in before

        now = monitoring.time.time()
        rooms.start_check(member, "chk", "occlusion", now, now + 20.0)
        # Evidence changes mid-check (the face drifted): the result holds.
        member["trust_evidence"]["face_distance"] = 0.59
        held = pipeline.verification()
        assert held["check_in_progress"] is True        # server-side only
        assert held["score"] == before["score"] and held["status"] == before["status"]
        summary = pipeline.summary()
        # What the room receives shows the held result and nothing else.
        _assert_nothing_reveals_a_check(summary)
        assert summary["trust_dashboard"]["badge"] == fusion.badge_for(before)

        rooms.end_check(member)
        after = pipeline.verification()
        assert "check_in_progress" not in after
        # Released: the new evidence is fused again. (The smoothed "score"
        # moves with the 10 s EMA, so compare this computation's raw score.)
        assert after["raw_score"] < before["raw_score"]
        _assert_nothing_reveals_a_check(pipeline.summary())
        await service.close()

    asyncio.run(run())


def test_a_check_past_its_deadline_counts_as_a_failed_attempt():
    room_id = _room_with_members(("member-a", "Alice"))
    service = monitoring.LiveKitMonitoringService()

    async def run():
        pipeline, member = _pipeline(_room_monitor_in_loop(service, room_id))
        now = monitoring.time.time()
        rooms.start_check(member, "chk", "liveness", now - 30.0, now - 10.0)
        fused = pipeline.verification()
        assert "check_in_progress" not in fused
        assert fused["status"] == fusion.UNVERIFIED
        assert fused["reason"] == fusion.REASON_LIVENESS_FAILED
        assert fusion.badge_for(fused) == fusion.RED
        await service.close()

    asyncio.run(run())


def test_a_check_pauses_the_staleness_clocks_but_never_the_window(monkeypatch):
    room_id = _room_with_members(("member-a", "Alice"))
    service = monitoring.LiveKitMonitoringService()
    clock = {"now": 1000.0}
    monkeypatch.setattr(monitoring.time, "monotonic", lambda: clock["now"])

    async def run():
        pipeline, member = _pipeline(_room_monitor_in_loop(service, room_id))
        window_start = pipeline.track_started_monotonic
        assessed = pipeline.last_assessed_monotonic
        wall = monitoring.time.time()
        rooms.start_check(member, "chk", "occlusion", wall, wall + 20.0)
        pipeline.verification()                   # check starts at 1000
        clock["now"] = 1012.0
        # 12 s without analysed frames is not "stale" while a check runs...
        assert pipeline.deviation_reason()[0] != monitoring.DEVIATION_STALE_FRAMES
        paused = pipeline.check_paused_monotonic
        pipeline.check_paused_monotonic = None
        # ...though it would be without the check.
        assert pipeline.deviation_reason()[0] == monitoring.DEVIATION_STALE_FRAMES
        pipeline.check_paused_monotonic = paused
        rooms.end_check(member)
        pipeline.verification()                   # check ends at 1012
        assert pipeline.last_assessed_monotonic == assessed + 12.0
        assert pipeline.track_started_monotonic == window_start
        assert pipeline.verification()["signals"]["behavioral"]["value"] is not None
        await service.close()

    asyncio.run(run())


def test_frames_are_not_analysed_while_a_check_runs(monkeypatch):
    room_id = _room_with_members(("member-a", "Alice"))
    service = monitoring.LiveKitMonitoringService()
    track = _fake_track("track-a")
    analysed, published = [], []

    class FakeVideoStream:
        def __init__(self, _track, **_kwargs):
            self.events = [
                SimpleNamespace(timestamp_us=100 * (i + 1), frame=SimpleNamespace(data=bytes([i])))
                for i in range(3)
            ]

        async def __anext__(self):
            if self.events:
                return self.events.pop(0)
            await asyncio.Event().wait()

        async def aclose(self):
            return None

    def analyze(*_args, **_kwargs):
        analysed.append(True)
        raise AssertionError("a frame was analysed during a check")

    sampled = []

    async def immediate_work(function, *args):
        return function(*args)

    monkeypatch.setattr(monitoring.rtc, "VideoStream", FakeVideoStream)
    monkeypatch.setattr(monitoring, "ANALYSIS_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr(monitoring, "run_bounded_frame_work", immediate_work)
    monkeypatch.setattr(monitoring, "process_livekit_video_frame", analyze)
    monkeypatch.setattr(monitoring, "_record_rejected_frame", analyze)

    async def run():
        room_monitor = _room_monitor_in_loop(service, room_id)
        pipeline, member = _pipeline(room_monitor)
        monkeypatch.setattr(
            service.deepfake_worker, "should_sample",
            lambda *args: sampled.append(args) or True,
        )
        monkeypatch.setattr(pipeline, "face_recheck_due", lambda _now: sampled.append("face") or True)

        async def publish(event):
            published.append(event)

        monkeypatch.setattr(service, "publish", publish)
        now = monitoring.time.time()
        rooms.start_check(member, "chk", "occlusion", now, now + 20.0)
        pipeline.track, pipeline.track_sid = track, track.sid
        pipeline.stream_task = room_monitor.spawn(pipeline._consume_track(track))
        for _ in range(20):
            await asyncio.sleep(0)
        assert analysed == [] and sampled == []
        assert published
        for event in published:
            _assert_nothing_reveals_a_check(event)
        assert pipeline.video_track_status == "subscribed"
        await pipeline.stop_track()
        await service.close()

    asyncio.run(run())


def test_sanitized_events_drop_any_check_flag():
    room_id = _room_with_members(("member-a", "Alice"))
    event = monitoring._empty_summary(room_id, "member-a")
    _assert_nothing_reveals_a_check(event)
    event["check_in_progress"] = True
    event["trust_dashboard"]["check_in_progress"] = True
    _assert_nothing_reveals_a_check(monitoring._sanitize_summary(event, room_id, "member-a"))


# ── retry prompt rules (step 4) ─────────────────────────────────────────────

def test_every_occlusion_instruction_is_distinct_and_names_no_side():
    texts = list(main.OCCLUSION_PROMPTS.values())
    assert len(set(texts)) == len(texts)
    assert set(main.OCCLUSION_ACTION_GROUPS) == set(main.OCCLUSION_PROMPTS)


def test_a_retry_never_repeats_the_action_family_or_its_wording():
    for first in [*main.IN_CALL_FACIAL_PROMPTS, *main.OCCLUSION_PROMPTS]:
        kind = (
            main.CHECK_KIND_OCCLUSION if first in main.OCCLUSION_PROMPTS
            else main.CHECK_KIND_LIVENESS
        )
        for _ in range(25):
            retry = main._select_retry_prompt({"kind": kind, "prompts": [first]})
            assert main._prompt_family(retry) != main._prompt_family(first), (first, retry)
            assert (retry in main.OCCLUSION_PROMPTS) == (kind == main.CHECK_KIND_OCCLUSION)
            if kind == main.CHECK_KIND_OCCLUSION:
                assert main.OCCLUSION_PROMPTS[retry] != main.OCCLUSION_PROMPTS[first]


def test_prompts_that_do_not_fit_the_capture_window_are_never_issued_in_calls(monkeypatch):
    assert main.DEFAULT_CHALLENGE_DURATION_SECONDS == 4.0
    for prompt in main.IN_CALL_EXCLUDED_PROMPTS:
        assert prompt in main.sessions.PROMPTS
        assert prompt not in main.IN_CALL_FACIAL_PROMPTS
    monkeypatch.setattr(main.random, "choice", lambda pool: pool[-1])
    issued = {main._select_live_challenge_prompt({"challenge_opportunities": 0})}
    assert not issued & main.IN_CALL_EXCLUDED_PROMPTS


# ── an unjudgeable last attempt (step 4 follow-up) ─────────────────────────

def test_an_insufficient_last_attempt_ends_the_hold_and_shows_unverified_yellow(monkeypatch):
    class Insufficient:
        def __init__(self, *_args, **_kwargs):
            pass

        def finish(self, timed_out=False):
            return {"status": "insufficient_camera_quality", "reason_code": "x"}

    monkeypatch.setattr(main, "OcclusionChallengeEvaluator", Insufficient)
    monkeypatch.setattr(main, "_select_live_challenge_prompt", lambda _s: "cover_mouth")
    room_id = _room_with_members(("member-a", "Alice"))
    a = _session("member-a", room_id=room_id)
    main._join_room(a, room_id)
    service = monitoring.LiveKitMonitoringService()

    async def run():
        pipeline, member = _pipeline(_room_monitor_in_loop(service, room_id))
        member["trust_evidence"] = a["trust_evidence"]
        before = pipeline.verification()
        assert fusion.badge_for(before) == fusion.GREEN

        main._issue_live_challenge(a)
        await main._sync_check_state(a)
        assert pipeline.verification()["check_in_progress"] is True
        assert main._finish_occlusion_challenge(a)["final"] is False   # attempt 1
        main._issue_live_challenge(a)
        result = main._finish_occlusion_challenge(a)                   # attempt 2
        assert result["final"] is True
        await main._sync_check_state(a)

        # The hold has ended, nothing was recorded as a failure...
        assert member["check_in_progress"] is False
        assert a["trust_evidence"]["liveness_outcomes"] == [1.0]
        fused = pipeline.verification()
        assert "check_in_progress" not in fused
        # ...and the badge is unverified YELLOW, not the held GREEN.
        assert fused["status"] == fusion.UNVERIFIED
        assert fused["reason"] == fusion.REASON_LIVENESS_INCONCLUSIVE
        assert fusion.badge_for(fused) == fusion.YELLOW

        # A later passing check clears it.
        main._record_liveness_outcome(a, True)
        assert fusion.badge_for(pipeline.verification()) == fusion.GREEN
        await service.close()

    asyncio.run(run())


def test_inconclusive_never_masks_a_failure_and_a_failure_clears_it():
    signals = {"face_match": 0.9, "behavioral": 0.9, "liveness": 1.0}
    fused = fusion.fuse_verification(
        "verified", signals, 20.0, liveness_failed=True, liveness_inconclusive=True,
    )
    assert (fused["reason"], fusion.badge_for(fused)) == (fusion.REASON_LIVENESS_FAILED, fusion.RED)
    session = _session("member-x")
    session["trust_evidence"]["liveness_inconclusive"] = True
    main._record_liveness_outcome(session, False)
    _signals, overrides = fusion.evidence_inputs(session["trust_evidence"])
    assert overrides == {
        "join_face_mismatch": False, "recheck_face_mismatch": False,
        "liveness_failed": True, "liveness_inconclusive": False,
    }
