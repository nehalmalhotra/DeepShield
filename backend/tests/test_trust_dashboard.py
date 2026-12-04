"""Trust Dashboard: four signals, the weighted overall score and the badge.

Covers verification_fusion (scores, badge, public_dashboard), the LiveKit
monitor (dashboard per participant, broadcast to every room member, face
re-check) and the call-session liveness evidence in api/main.py.
"""
import asyncio
import json
import math

import pytest
from fastapi.testclient import TestClient

import api.main as main
import livekit_monitoring as monitoring
import rooms
import verification_fusion as fusion

from tests.test_livekit_monitoring import _room_monitor_in_loop, _room_with_members


WEIGHTS = {"face_match": 0.30, "behavioral": 0.35, "genconvit": 0.15, "liveness": 0.20,
           "appearance": 0.0}  # appearance: off until a check is enabled
ALL = {"face_match": 0.9, "behavioral": 0.9, "genconvit": 0.9, "liveness": 1.0}


def _fuse(signals=None, identity="verified", elapsed=20.0, **kwargs):
    kwargs.setdefault("min_available_weight", 0.55)
    return fusion.fuse_verification(
        identity,
        ALL if signals is None else signals,
        elapsed,
        weights=WEIGHTS,
        verified_min_score=0.5,
        window_seconds=15.0,
        **kwargs,
    )


def _uniform(value):
    return {name: value for name in WEIGHTS}


# ── defaults ───────────────────────────────────────────────────────────────

def test_default_weights_and_thresholds():
    assert fusion.FUSION_WEIGHTS == pytest.approx(WEIGHTS)
    assert sum(fusion.FUSION_WEIGHTS.values()) == pytest.approx(1.0)
    assert fusion.BADGE_GREEN_MIN == pytest.approx(0.65)
    assert fusion.BADGE_YELLOW_MIN == pytest.approx(0.50)
    # The badge's yellow bound and the verified threshold are one value.
    assert fusion.FUSION_VERIFIED_MIN_SCORE == fusion.BADGE_YELLOW_MIN
    # No single signal, and not face + liveness alone, reaches the minimum.
    assert max(fusion.FUSION_WEIGHTS.values()) < fusion.FUSION_MIN_AVAILABLE_WEIGHT
    assert (
        fusion.FUSION_WEIGHTS["face_match"] + fusion.FUSION_WEIGHTS["liveness"]
        < fusion.FUSION_MIN_AVAILABLE_WEIGHT
    )
    assert fusion.LIVENESS_HISTORY_N == 3
    assert monitoring.FACE_RECHECK_SECONDS == pytest.approx(10.0)


# ── badge thresholds ───────────────────────────────────────────────────────

@pytest.mark.parametrize("score, badge, status", [
    (1.0, "green", "verified"),
    (0.65, "green", "verified"),
    (0.64, "yellow", "verified"),
    (0.50, "yellow", "verified"),
    (0.49, "red", "unverified"),
    (0.0, "red", "unverified"),
])
def test_badge_thresholds(score, badge, status):
    fused = _fuse(_uniform(score))
    assert fused["score"] == pytest.approx(score)
    assert fused["status"] == status
    assert fusion.badge_for(fused) == badge


def test_badge_is_grey_while_checking():
    assert fusion.badge_for(_fuse(elapsed=3.0)) == "grey"
    insufficient = _fuse({"face_match": 0.9, "liveness": 1.0})
    assert insufficient["reason"] == "insufficient_signals"
    assert fusion.badge_for(insufficient) == "grey"
    assert fusion.badge_for(None) == "grey"


@pytest.mark.parametrize("kwargs, reason", [
    ({"identity": "incomplete"}, "identity_not_verified"),
    ({"join_face_mismatch": True}, "face_mismatch"),
    ({"liveness_failed": True}, "liveness_challenge_failed"),
    ({"baseline_unavailable_reason": "NO_BASELINE"}, "NO_BASELINE"),
])
def test_hard_overrides_are_red_even_with_perfect_signals(kwargs, reason):
    fused = _fuse(_uniform(1.0), **kwargs)
    assert fused["status"] == "unverified"
    assert fused["reason"] == reason
    assert fused["score"] is None
    assert fusion.badge_for(fused) == "red"
    assert reason in fusion.REASONS


@pytest.mark.parametrize("override", ["join_face_mismatch", "liveness_failed"])
def test_hard_overrides_apply_inside_the_verification_window(override):
    fused = _fuse(elapsed=1.0, **{override: True})
    assert fusion.badge_for(fused) == "red"


@pytest.mark.parametrize("signals, elapsed, kwargs", [
    (ALL, 20.0, {}),
    (_uniform(0.6), 20.0, {}),
    (_uniform(0.2), 20.0, {}),
    (ALL, 2.0, {}),
    ({"behavioral": 0.9}, 20.0, {}),
    (ALL, 20.0, {"liveness_failed": True}),
])
def test_status_and_badge_always_agree(signals, elapsed, kwargs):
    fused = _fuse(signals, elapsed=elapsed, **kwargs)
    expected = {"verified": {"green", "yellow"}, "unverified": {"red"}, "checking": {"grey"}}
    assert fusion.badge_for(fused) in expected[fused["status"]]


# ── renormalization ────────────────────────────────────────────────────────

@pytest.mark.parametrize("names", [
    ("behavioral",),
    ("face_match", "behavioral"),
    ("face_match", "behavioral", "liveness"),
    ("face_match", "behavioral", "genconvit", "liveness"),
])
def test_weights_renormalize_over_one_to_four_available_signals(names):
    values = {"face_match": 0.7, "behavioral": 0.9, "genconvit": 0.4, "liveness": 1.0}
    signals = {name: (values[name] if name in names else None) for name in WEIGHTS}
    fused = _fuse(signals, min_available_weight=0.0)

    weight = sum(WEIGHTS[name] for name in names)
    expected = sum(WEIGHTS[name] * values[name] for name in names) / weight
    assert fused["score"] == pytest.approx(expected)
    assert fused["available_weight"] == pytest.approx(weight)
    assert fused["signals_used"] == sorted(names)
    contributions = [d["contribution"] for d in fused["signals"].values() if d["contribution"] is not None]
    assert sum(contributions) == pytest.approx(fused["score"])


def test_a_missing_signal_is_never_treated_as_zero():
    base = {"face_match": 0.8, "behavioral": 0.8, "liveness": 0.8}
    missing = _fuse({**base, "genconvit": None})
    as_zero = _fuse({**base, "genconvit": 0.0})
    assert missing["score"] == pytest.approx(0.8)
    assert as_zero["score"] < missing["score"]
    dashboard = fusion.public_dashboard(missing, fusion.badge_for(missing))
    assert dashboard["signals"]["deepfake"] == {"score": None, "available": False, "weight": 0.15}


# ── signal mappings ────────────────────────────────────────────────────────

@pytest.mark.parametrize("distance, expected", [
    (0.0, 1.0),
    (0.24, 0.991),
    (0.3, 0.971),
    (0.35, 0.925),
    (0.4, 0.817),
    (0.45, 0.614),
    (0.51, 0.296),
    (0.6, 0.0),
    (0.9, 0.0),
    (None, None),
    (math.nan, None),
    (-0.1, None),
])
def test_face_match_score_mapping(distance, expected):
    score = fusion.face_match_score(distance, 0.6)
    assert score == (None if expected is None else pytest.approx(expected, abs=1e-3))


def test_face_match_score_is_high_for_genuine_and_low_near_the_threshold():
    # Enrollment / gaze distances of real users (0.24-0.32) score 0.95+;
    # the closest impostor pair in calibration (0.51) stays below 0.3.
    for genuine in (0.24, 0.28, 0.32):
        assert fusion.face_match_score(genuine, 0.6) >= 0.95
    assert fusion.face_match_score(0.511, 0.6) < 0.3
    scores = [fusion.face_match_score(d / 100, 0.6) for d in range(0, 61)]
    assert scores == sorted(scores, reverse=True)  # monotonic
    assert scores[-1] == 0.0


def test_face_match_score_needs_a_threshold():
    assert fusion.face_match_score(0.2, None) is None
    assert fusion.face_match_score(0.2, 0) is None


@pytest.mark.parametrize("outcomes, expected, failed", [
    ([], None, False),
    ([1.0], 1.0, False),                      # join gaze pass
    ([1.0, 1.0], 1.0, False),                 # + in-call pass
    ([1.0, 1.0, 0.0], 2 / 3, True),           # + failure
    ([1.0, 1.0, 0.0, 0.0], 1 / 3, True),      # + timeout: only the last 3 count
    ([1.0, 0.0, 0.0, 1.0], 1 / 3, False),     # a later pass clears the override
])
def test_liveness_score_sequence(outcomes, expected, failed):
    assert fusion.liveness_score(outcomes, history=3) == (
        None if expected is None else pytest.approx(expected)
    )
    signals, overrides = fusion.evidence_inputs({"liveness_outcomes": outcomes})
    assert signals["liveness"] == (None if expected is None else pytest.approx(expected))
    assert overrides["liveness_failed"] is failed


def test_evidence_inputs_without_evidence_are_unavailable():
    signals, overrides = fusion.evidence_inputs(None)
    assert signals == {"face_match": None, "liveness": None}
    assert overrides == {
        "join_face_mismatch": False, "recheck_face_mismatch": False,
        "liveness_failed": False, "liveness_inconclusive": False,
    }


def test_join_evidence_from_the_session():
    evidence = main._new_trust_evidence(0.24, gaze_passed=True)
    signals, overrides = fusion.evidence_inputs(evidence)
    assert signals["face_match"] == pytest.approx(
        fusion.face_match_score(0.24, main.JOIN_FACE_MATCH_THRESHOLD)
    )
    assert signals["face_match"] > 0.95
    assert signals["liveness"] == 1.0
    assert overrides["join_face_mismatch"] is False

    mismatch = main._new_trust_evidence(main.JOIN_FACE_MATCH_THRESHOLD, gaze_passed=True)
    assert fusion.evidence_inputs(mismatch)[1]["join_face_mismatch"] is True
    assert fusion.evidence_inputs(mismatch)[0]["face_match"] == 0.0


# ── public_dashboard ───────────────────────────────────────────────────────

FORBIDDEN = (
    "frame", "landmark", "encoding", "logit", "distance", "phone", "baseline",
    "contribution", "available_weight", "mean", "std", "probabilit",
)


def test_public_dashboard_shape_and_rounding():
    fused = _fuse({"face_match": 0.876543, "behavioral": 0.912345, "genconvit": None, "liveness": 1.0})
    dashboard = fusion.public_dashboard(fused, fusion.badge_for(fused), "2026-11-29T12:00:00+00:00")

    assert set(dashboard) == {
        "overall", "badge", "label", "reason", "signals", "updated_at",
    }
    assert dashboard["badge"] == "green" and dashboard["label"] == "Verified"
    assert dashboard["overall"] == round(fused["score"], 2)
    assert set(dashboard["signals"]) == {"face_match", "behavioral", "deepfake", "liveness"}
    assert dashboard["signals"]["face_match"] == {"score": 0.88, "available": True, "weight": 0.3}
    assert dashboard["signals"]["behavioral"]["score"] == 0.91
    for item in dashboard["signals"].values():
        assert set(item) == {"score", "available", "weight"}


def test_public_dashboard_carries_no_forbidden_fields():
    fused = _fuse()
    fused["signals"]["face_match"]["distance"] = 0.31
    fused["face_encoding"] = [0.1] * 128
    dashboard = fusion.public_dashboard(fused, fusion.badge_for(fused))
    text = json.dumps(dashboard).lower()
    for word in FORBIDDEN:
        assert word not in text, word


@pytest.mark.parametrize("badge, label", [
    ("green", "Verified"), ("yellow", "Uncertain"), ("red", "High risk"),
    ("grey", "Checking"), ("bogus", "Checking"),
])
def test_badge_labels_are_neutral(badge, label):
    assert fusion.public_dashboard(_fuse(), badge)["label"] == label


def test_sanitizer_drops_unknown_dashboard_fields():
    room_id = "ROOM01"
    event = monitoring._empty_summary(room_id, "member-a")
    event["trust_dashboard"] = {
        "overall": 0.912, "badge": "green", "label": "Deepfake!", "reason": "x" * 300,
        "face_distance": 0.2,
        "signals": {
            "face_match": {"score": 1.7, "available": True, "weight": 0.3, "distance": 0.1},
            "extra": {"score": 0.5},
        },
        "updated_at": "not a time",
    }
    clean = monitoring._sanitize_summary(event, room_id, "member-a")["trust_dashboard"]
    assert clean["overall"] == 0.91
    assert clean["label"] == "Verified"
    assert clean["reason"] == "insufficient_signals"
    assert clean["updated_at"] is None
    assert "face_distance" not in clean
    assert set(clean["signals"]) == {"face_match", "behavioral", "deepfake", "liveness"}
    assert clean["signals"]["face_match"] == {"score": None, "available": False, "weight": 0.3}


# ── monitoring integration ─────────────────────────────────────────────────

class _Socket:
    def __init__(self):
        self.sent = []

    async def send_json(self, message):
        self.sent.append(message)


def _evidence(distance=0.12, outcomes=(1.0,)):
    return {
        "face_distance": distance, "face_threshold": 0.6, "join_face_mismatch": False,
        "liveness_outcomes": list(outcomes),
    }


def _fresh_pipeline(room_monitor, identity):
    pipeline = monitoring.ParticipantPipeline(
        room_monitor,
        identity,
        rooms.get_room(room_monitor.room_id)["members"][identity],
        "established",
        {"status": "available", "snapshot": None, "reason_codes": []},
    )
    room_monitor.pipelines[identity] = pipeline
    now = monitoring.time.monotonic()
    pipeline.track_started_monotonic = now - 20.0
    pipeline.last_assessed_risk = {"status": "low_risk", "risk": 0.1}
    pipeline.last_assessed_monotonic = now
    return pipeline


def test_every_room_member_receives_every_participants_dashboard(monkeypatch):
    monkeypatch.setenv("DEEPSHIELD_VERIFICATION_DEBUG", "false")
    room_id = _room_with_members(("member-a", "Alice"), ("member-b", "Bob"), ("member-c", "Cara"))
    members = rooms.get_room(room_id)["members"]
    sockets = {identity: _Socket() for identity in members}
    for identity, member in members.items():
        member["ws"] = sockets[identity]
    members["member-a"]["trust_evidence"] = _evidence()
    members["member-b"]["trust_evidence"] = _evidence(outcomes=(1.0, 0.0))
    service = monitoring.LiveKitMonitoringService()

    async def run():
        room_monitor = _room_monitor_in_loop(service, room_id)
        for identity in ("member-a", "member-b"):
            await service.publish(_fresh_pipeline(room_monitor, identity).summary())
        snapshot = service.snapshot(room_id)
        await service.close()
        return snapshot

    snapshot = asyncio.run(run())

    for identity, socket in sockets.items():
        updates = [m for m in socket.sent if m["type"] == "monitoring_update"]
        by_participant = {m["participant_identity"]: m["trust_dashboard"] for m in updates}
        assert set(by_participant) == {"member-a", "member-b"}, identity
        assert by_participant["member-a"]["badge"] == "green"
        assert by_participant["member-b"]["badge"] == "red"
        assert by_participant["member-b"]["reason"] == "liveness_challenge_failed"
        for message in updates:
            assert "verification_debug" not in message
            text = json.dumps(message["trust_dashboard"]).lower()
            for word in FORBIDDEN:
                assert word not in text

    dashboards = {entry["participant_identity"]: entry["trust_dashboard"] for entry in snapshot}
    assert set(dashboards) == {"member-a", "member-b", "member-c"}
    assert dashboards["member-c"]["badge"] == "grey"
    assert dashboards["member-c"]["signals"]["face_match"]["available"] is False


def test_dashboard_is_throttled_and_unchanged_updates_are_not_rebroadcast(monkeypatch):
    room_id = _room_with_members(("member-a", "Alice"))
    member = rooms.get_room(room_id)["members"]["member-a"]
    member["trust_evidence"] = _evidence()
    socket = _Socket()
    member["ws"] = socket
    service = monitoring.LiveKitMonitoringService()

    async def run():
        room_monitor = _room_monitor_in_loop(service, room_id)
        pipeline = _fresh_pipeline(room_monitor, "member-a")
        first = pipeline.summary()["trust_dashboard"]
        await service.publish(pipeline.summary())
        await service.publish(pipeline.summary())

        # Within the interval a value change waits...
        member["trust_evidence"]["face_distance"] = 0.40  # still green
        assert pipeline.summary()["trust_dashboard"] is first
        # ...after it, the new value is sent with a new updated_at.
        pipeline.last_dashboard_monotonic -= monitoring.TRUST_DASHBOARD_MIN_INTERVAL_SECONDS
        second = pipeline.summary()["trust_dashboard"]
        # Displayed scores are an EMA (alpha 0.3): 1.0 -> 0.82 shows 0.95.
        assert second["signals"]["face_match"]["score"] == 0.95
        assert second["updated_at"] >= first["updated_at"]

        # A badge change is not held back by the interval.
        member["trust_evidence"]["liveness_outcomes"].append(0.0)
        assert pipeline.summary()["trust_dashboard"]["badge"] == "red"
        await service.close()

    asyncio.run(run())
    assert len([m for m in socket.sent if m["type"] == "monitoring_update"]) == 1


def test_debug_detail_stays_hidden_when_debug_is_off(monkeypatch):
    monkeypatch.setenv("DEEPSHIELD_VERIFICATION_DEBUG", "false")
    room_id = _room_with_members(("member-a", "Alice"))
    rooms.get_room(room_id)["members"]["member-a"]["trust_evidence"] = _evidence()
    service = monitoring.LiveKitMonitoringService()

    async def run():
        room_monitor = _room_monitor_in_loop(service, room_id)
        summary = _fresh_pipeline(room_monitor, "member-a").summary()
        assert "verification_debug" not in summary
        summary["verification_debug"] = {"score": 0.9, "signals": {}}
        await service.publish(summary)
        latest = room_monitor.latest["member-a"]
        await service.close()
        return latest

    latest = asyncio.run(run())
    assert "verification_debug" not in latest
    assert set(latest["verification_result"]) == {"status", "reason"}
    assert "contribution" not in json.dumps(latest["trust_dashboard"])


# ── in-call face re-check ──────────────────────────────────────────────────

def test_face_recheck_refreshes_the_face_distance(monkeypatch):
    room_id = _room_with_members(("member-a", "Alice"))
    member = rooms.get_room(room_id)["members"]["member-a"]
    member["trust_evidence"] = _evidence(distance=0.1)
    enrolled = [0.0] * 128
    live = [0.0] * 127 + [0.42]
    calls = []

    def encoder(frame, box):
        calls.append(box)
        return live

    monkeypatch.setattr(monitoring, "FACE_ENCODER", encoder)
    monkeypatch.setattr(monitoring.cv_engine, "is_identity_frontal", lambda _l: True)
    monkeypatch.setattr(monitoring.cv_engine, "face_box", lambda *_a: (10, 50, 50, 10))
    service = monitoring.LiveKitMonitoringService()

    async def run():
        room_monitor = _room_monitor_in_loop(service, room_id)
        pipeline = _fresh_pipeline(room_monitor, "member-a")
        pipeline.enrolled_encoding = enrolled
        now = monitoring.time.monotonic()
        assert pipeline.face_recheck_due(now)
        pipeline.last_face_check_monotonic = now
        assert not pipeline.face_recheck_due(now + 1.0)
        assert pipeline.face_recheck_due(now + monitoring.FACE_RECHECK_SECONDS)

        frame = monitoring.np.zeros((60, 60, 3), dtype=monitoring.np.uint8)
        await pipeline.recheck_face(frame, [object()])
        fused = pipeline.verification()
        await service.close()
        return fused

    fused = asyncio.run(run())
    assert calls == [(10, 50, 50, 10)]
    # Median of the join distance (seed) and the first in-call sample.
    assert member["trust_evidence"]["face_distance"] == pytest.approx(0.26)
    assert member["trust_evidence"]["face_source"] == "recheck"
    assert fused["signals"]["face_match"]["value"] == pytest.approx(
        fusion.face_match_score(0.26, 0.6)
    )
    assert monitoring._face_recheck_in_flight is False


def test_face_recheck_median_only_for_good_samples_and_mismatch_wins(monkeypatch):
    room_id = _room_with_members(("member-a", "Alice"))
    member = rooms.get_room(room_id)["members"]["member-a"]
    member["trust_evidence"] = _evidence(distance=0.28)
    samples = iter([0.30, 0.58, 0.32, 0.55, 0.57])
    monkeypatch.setattr(
        monitoring, "FACE_ENCODER", lambda *_a: [0.0] * 127 + [next(samples)]
    )
    monkeypatch.setattr(monitoring.cv_engine, "is_identity_frontal", lambda _l: True)
    monkeypatch.setattr(monitoring.cv_engine, "face_box", lambda *_a: (10, 50, 50, 10))
    service = monitoring.LiveKitMonitoringService()
    seen = []

    async def run():
        pipeline = _fresh_pipeline(_room_monitor_in_loop(service, room_id), "member-a")
        pipeline.enrolled_encoding = [0.0] * 128
        frame = monitoring.np.zeros((60, 60, 3), dtype=monitoring.np.uint8)
        for _ in range(5):
            await pipeline.recheck_face(frame, [object()])
            seen.append(round(member["trust_evidence"]["face_distance"], 2))
        await service.close()

    asyncio.run(run())
    # [0.28, 0.30] -> 0.29 (median of good samples); 0.58 >= 0.55 is a
    # mismatch: taken at once, history cleared; a good 0.32 starts a new
    # median; 0.55 and 0.57 are mismatches again, each taken at once.
    assert seen == [0.29, 0.58, 0.32, 0.55, 0.57]


def test_a_skipped_face_sample_is_retried_soon(monkeypatch):
    room_id = _room_with_members(("member-a", "Alice"))
    rooms.get_room(room_id)["members"]["member-a"]["trust_evidence"] = _evidence()
    monkeypatch.setattr(monitoring.cv_engine, "is_identity_frontal", lambda _l: False)
    service = monitoring.LiveKitMonitoringService()

    async def run():
        pipeline = _fresh_pipeline(_room_monitor_in_loop(service, room_id), "member-a")
        pipeline.enrolled_encoding = [0.0] * 128
        now = monitoring.time.monotonic()
        pipeline.last_face_check_monotonic = now
        frame = monitoring.np.zeros((60, 60, 3), dtype=monitoring.np.uint8)
        await pipeline.recheck_face(frame, [object()])
        due = pipeline.face_recheck_due(now + monitoring.FACE_RECHECK_RETRY_SECONDS + 0.5)
        await service.close()
        return due

    assert asyncio.run(run()) is True


@pytest.mark.parametrize("user, label", [
    ({"face_encoding_provenance": {"version": 1, "encoder": "dlib_resnet_128d",
                                   "box_source": "mediapipe_face_mesh"}}, "mediapipe_box"),
    ({"face_encoding_provenance": {"version": 1, "encoder": "dlib_resnet_128d",
                                   "box_source": "hog"}}, "hog"),
    ({}, "unmarked"),
    (None, "unmarked"),
])
def test_template_label(user, label):
    assert monitoring._template_label(user) == label


def test_face_recheck_skips_unusable_frames_and_keeps_the_previous_value(monkeypatch):
    monkeypatch.setattr(monitoring.cv_engine, "is_identity_frontal", lambda _l: False)
    monkeypatch.setattr(
        monitoring, "FACE_ENCODER", lambda *_a: pytest.fail("profile frames are not encoded")
    )
    frame = monitoring.np.zeros((60, 60, 3), dtype=monitoring.np.uint8)
    assert monitoring._face_distance_to_template(frame, [object()], [0.0] * 128) is None


def test_face_recheck_is_not_due_without_a_template_or_while_another_runs(monkeypatch):
    room_id = _room_with_members(("member-a", "Alice"))
    rooms.get_room(room_id)["members"]["member-a"]["trust_evidence"] = _evidence()
    service = monitoring.LiveKitMonitoringService()

    async def run():
        pipeline = _fresh_pipeline(_room_monitor_in_loop(service, room_id), "member-a")
        now = monitoring.time.monotonic()
        assert not pipeline.face_recheck_due(now)  # no enrolled template
        pipeline.enrolled_encoding = [0.0] * 128
        monkeypatch.setattr(monitoring, "_face_recheck_in_flight", True)
        assert not pipeline.face_recheck_due(now)
        monkeypatch.setattr(monitoring, "_face_recheck_in_flight", False)
        monkeypatch.setattr(monitoring, "FACE_RECHECK_SECONDS", 0.0)
        assert not pipeline.face_recheck_due(now)
        await service.close()

    asyncio.run(run())


# ── call session liveness evidence (api/main.py) ───────────────────────────

@pytest.fixture()
def clean_state():
    main.CALL_TOKENS.clear()
    rooms.ROOMS.clear()
    rooms._MEMBER_ROOMS.clear()
    yield
    main.CALL_TOKENS.clear()
    rooms.ROOMS.clear()
    rooms._MEMBER_ROOMS.clear()


def _session(**extra):
    return {
        "phone": "9876543210", "member_id": "mid-live", "name": "Alice",
        "identity_verification_status": "verified", "gaze_verification_status": "passed",
        "room_id": None, "tracker": main.EscalationTracker(),
        "challenge_prompt": None, "challenge_started_at": None,
        "trust_evidence": main._new_trust_evidence(0.2, gaze_passed=True),
        **extra,
    }


def test_room_member_shares_the_session_evidence_but_never_serializes_it(clean_state):
    session = _session()
    room_id = rooms.create_room()
    member_id = main._join_room(session, room_id)
    member = rooms.get_room(room_id)["members"][member_id]
    assert member["trust_evidence"] is session["trust_evidence"]

    main._record_liveness_outcome(session, True)
    assert member["trust_evidence"]["liveness_outcomes"] == [1.0, 1.0]
    for entry in rooms.snapshot(room_id):
        assert "trust_evidence" not in entry
    assert "trust_evidence" not in main._member_update_message(member)


def test_a_timed_out_challenge_records_a_failed_outcome(clean_state):
    session = _session(challenge_prompt="blink_smile",
                       challenge_started_at=main.time.time() - 10_000)
    assert main._expire_stale_challenge(session) == "timed_out"
    assert session["trust_evidence"]["liveness_outcomes"] == [1.0, 0.0]
    assert fusion.evidence_inputs(session["trust_evidence"])[1]["liveness_failed"] is True


@pytest.mark.parametrize("status, outcomes", [
    ("passed", [1.0, 1.0]),
    ("failed", [1.0, 0.0]),
    ("insufficient_camera_quality", [1.0]),
])
def test_occlusion_outcomes_feed_liveness(clean_state, status, outcomes):
    class Evaluator:
        def finish(self, timed_out=False):
            return {"status": status, "reason_code": "x"}

    session = _session(occlusion_challenge={"challenge_id": "c1", "evaluator": Evaluator()})
    main._finish_occlusion_challenge(session)
    assert session["trust_evidence"]["liveness_outcomes"] == outcomes


def test_a_session_without_evidence_starts_from_its_gaze_result(clean_state):
    passed = {"gaze_verification_status": "passed"}
    assert main._trust_evidence(passed)["liveness_outcomes"] == [1.0]
    assert main._trust_evidence(passed)["face_distance"] is None
    assert main._trust_evidence({})["liveness_outcomes"] == []


def test_a_passed_in_call_challenge_is_recorded(clean_state, monkeypatch):
    monkeypatch.setenv("DEBUG_METRICS", "1")
    monkeypatch.setattr(main, "_select_live_challenge_prompt", lambda _s: "blink_smile")
    room_id = rooms.create_room()
    session = _session(room_id=room_id, next_challenge_at=main.time.time(), revoked=False,
                       created=main.time.time())
    main._join_room(session, room_id)
    main.CALL_TOKENS["trust-dash"] = session

    with TestClient(main.app).websocket_connect("/call/monitor?token=trust-dash") as ws:
        types = [ws.receive_json()["type"] for _ in range(4)]
        assert types[-1] == "challenge"
        ws.send_json({"type": "challenge_response", "passed": True})
        assert ws.receive_json()["liveness_status"] == "passed"

    assert session["trust_evidence"]["liveness_outcomes"] == [1.0, 1.0]


def _recheck_logs(monkeypatch, caplog, frontal):
    room_id = _room_with_members(("member-a", "Alice"))
    member = rooms.get_room(room_id)["members"]["member-a"]
    member["trust_evidence"] = _evidence(distance=0.1)
    monkeypatch.setattr(monitoring, "FACE_ENCODER", lambda _f, _b: [0.0] * 127 + [0.42])
    monkeypatch.setattr(monitoring.cv_engine, "is_identity_frontal", lambda _l: frontal)
    monkeypatch.setattr(monitoring.cv_engine, "face_box", lambda *_a: (10, 50, 50, 10))
    monkeypatch.setattr(monitoring.cv_engine, "head_pose_proxies", lambda _l: (0.031, 0.142))
    service = monitoring.LiveKitMonitoringService()

    async def run():
        pipeline = _fresh_pipeline(_room_monitor_in_loop(service, room_id), "member-a")
        pipeline.enrolled_encoding = [0.0] * 128
        frame = monitoring.np.zeros((48, 64, 3), dtype=monitoring.np.uint8)
        with caplog.at_level("INFO", logger=monitoring.logger.name):
            await pipeline.recheck_face(frame, [object()])
        await service.close()

    asyncio.run(run())
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("FACE_RECHECK")]


def test_every_in_call_face_sample_is_logged_with_its_distance(monkeypatch, caplog):
    (line,) = _recheck_logs(monkeypatch, caplog, frontal=True)
    assert "participant=member-a status=measured distance=0.4200 threshold=0.60" in line
    assert "face_match_score=0.75" in line                 # this sample's score
    assert "median_distance=0.2600 median_score=0.99 samples=2" in line  # join 0.1 + 0.42
    assert "encoder=dlib_resnet_128d@mediapipe_box template=unmarked faces=1" in line
    assert "frame=64x48 face_box=40x40 yaw=0.031 pitch=0.142" in line


def test_an_unusable_in_call_face_sample_is_logged_too(monkeypatch, caplog):
    (line,) = _recheck_logs(monkeypatch, caplog, frontal=False)
    assert "status=not_frontal distance=N/A" in line and "face_match_score=N/A" in line
    assert "median_distance=N/A" in line and "samples=0" in line
    assert "frame=64x48 face_box=N/A" in line


def test_the_received_resolution_is_logged_on_the_first_frame_and_on_changes(
    monkeypatch, caplog,
):
    from types import SimpleNamespace

    room_id = _room_with_members(("member-a", "Alice"))
    service = monitoring.LiveKitMonitoringService()
    sizes = [(640, 480), (640, 480), (1280, 720), (1280, 720)]

    class FakeVideoStream:
        def __init__(self, _track, **_kwargs):
            self.events = [
                SimpleNamespace(timestamp_us=100 * (i + 1),
                                frame=SimpleNamespace(data=bytes([i]), width=w, height=h))
                for i, (w, h) in enumerate(sizes)
            ]

        async def __anext__(self):
            if self.events:
                return self.events.pop(0)
            await asyncio.Event().wait()

        async def aclose(self):
            return None

    monkeypatch.setattr(monitoring.rtc, "VideoStream", FakeVideoStream)
    monkeypatch.setattr(monitoring, "ANALYSIS_INTERVAL_SECONDS", 3600.0)   # analyse nothing

    async def run():
        room_monitor = _room_monitor_in_loop(service, room_id)
        pipeline = _fresh_pipeline(room_monitor, "member-a")
        track = SimpleNamespace(sid="TR_cam", kind=None)
        pipeline.track, pipeline.track_sid = track, track.sid
        pipeline.last_analysis_monotonic = monitoring.time.monotonic()
        with caplog.at_level("INFO", logger=monitoring.logger.name):
            pipeline.stream_task = room_monitor.spawn(pipeline._consume_track(track))
            for _ in range(20):
                await asyncio.sleep(0)
        await pipeline.stop_track()
        await service.close()

    asyncio.run(run())
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("TRACK_RESOLUTION")]
    assert lines == [
        "TRACK_RESOLUTION room=%s participant=member-a track=TR_cam width=640 height=480 "
        "previous=N/A" % room_id,
        "TRACK_RESOLUTION room=%s participant=member-a track=TR_cam width=1280 height=720 "
        "previous=640x480" % room_id,
    ]
