"""In-call scoring: fast face-mismatch drop, liveness-aware GenConViT, and
behavioral scoring adapted to call conditions."""

import asyncio
import time

import pytest
from livekit import rtc

import api.main as main
import livekit_monitoring as monitoring
import rooms
import sessions
import verification_fusion as fusion
from tests.test_livekit_monitoring import _room_monitor_in_loop, _room_with_members
from tests.test_trust_dashboard import _evidence, _fresh_pipeline
from validators import liveBaselineAdaptation as adaptation
from validators.behavioralRisk import assess_live_behaviour


# ── 1. Face match ──────────────────────────────────────────────────────────

def test_good_samples_use_the_median():
    history, used, kind = fusion.next_face_distance([0.28], 0.40, 0.6, current=0.28)
    assert (history, kind) == ([0.28, 0.40], fusion.FACE_RECHECK_MEDIAN)
    assert used == pytest.approx(0.34)


def test_one_stranger_sample_drops_at_once_and_clears_the_median():
    history, used, kind = fusion.next_face_distance(
        [0.29, 0.30, 0.31], 0.56, 0.6, current=0.30
    )
    assert (history, used, kind) == ([], 0.56, fusion.FACE_RECHECK_MISMATCH)


def test_a_mismatch_sample_never_raises_the_score():
    # Already at a mismatch of 0.70: a "better" mismatch of 0.57 keeps 0.70.
    _history, used, _kind = fusion.next_face_distance([], 0.57, 0.6, current=0.70)
    assert used == 0.70


def test_a_sample_between_the_bounds_is_used_alone():
    history, used, kind = fusion.next_face_distance([0.30, 0.31], 0.50, 0.6, current=0.30)
    assert (history, used, kind) == ([0.30, 0.31], 0.50, fusion.FACE_RECHECK_SINGLE)


def test_a_lower_match_threshold_lowers_the_mismatch_bound():
    _h, _used, kind = fusion.next_face_distance([], 0.52, 0.5)
    assert kind == fusion.FACE_RECHECK_MISMATCH


def test_verdict_hold_default_is_15_seconds():
    assert fusion.FUSION_VERDICT_HOLD_SECONDS == 15.0


def _run_rechecks(monkeypatch, samples, join=0.30):
    """Verified real user, then the given re-check samples; returns per
    sample (face_distance, fused, dashboard) after it."""
    room_id = _room_with_members(("member-a", "Alice"))
    member = rooms.get_room(room_id)["members"]["member-a"]
    member["identity_verification_status"] = "verified"
    member["trust_evidence"] = _evidence(distance=join)
    values = iter(samples)
    monkeypatch.setattr(monitoring, "FACE_ENCODER", lambda *_a: [0.0] * 127 + [next(values)])
    monkeypatch.setattr(monitoring.cv_engine, "is_identity_frontal", lambda _l: True)
    monkeypatch.setattr(monitoring.cv_engine, "face_box", lambda *_a: (10, 50, 50, 10))
    service = monitoring.LiveKitMonitoringService()
    seen = []

    async def run():
        pipeline = _fresh_pipeline(_room_monitor_in_loop(service, room_id), "member-a")
        pipeline.enrolled_encoding = [0.0] * 128
        before = pipeline.verification()
        seen.append((join, before, pipeline.trust_dashboard(before)))
        frame = monitoring.np.zeros((60, 60, 3), dtype=monitoring.np.uint8)
        for _ in samples:
            await pipeline.recheck_face(frame, [object()])
            pipeline.last_assessed_monotonic = monitoring.time.monotonic()
            fused = pipeline.verification()
            seen.append((
                member["trust_evidence"]["face_distance"], fused,
                pipeline.trust_dashboard(fused),
            ))
        await service.close()

    asyncio.run(run())
    return seen


def test_real_to_stranger_turns_red_within_one_recheck(monkeypatch):
    seen = _run_rechecks(monkeypatch, [0.31, 0.32, 0.72])
    assert seen[0][1]["status"] == fusion.VERIFIED
    assert seen[2][2]["badge"] == fusion.GREEN
    distance, fused, dashboard = seen[3]
    assert distance == 0.72
    assert fused["status"] == fusion.UNVERIFIED
    assert fused["reason"] == fusion.REASON_FACE_MISMATCH
    assert dashboard["badge"] == fusion.RED
    # The displayed face score is the new one, not an average with the old.
    assert dashboard["signals"]["face_match"]["score"] == 0.0


def test_a_near_threshold_stranger_drops_face_match_at_once(monkeypatch):
    # 0.57: below the 0.60 match threshold, but a mismatch for the in-call
    # score. Old behaviour: median(0.30, 0.31, 0.57) = 0.31 -> ~0.95.
    seen = _run_rechecks(monkeypatch, [0.31, 0.57])
    distance, fused, dashboard = seen[2]
    assert distance == 0.57
    assert fused["signals"]["face_match"]["value"] == pytest.approx(
        fusion.face_match_score(0.57, 0.6)
    )
    assert fused["signals"]["face_match"]["value"] < 0.2
    assert dashboard["signals"]["face_match"]["score"] < 0.2
    # Smoothing was bypassed: the fused score is this computation's own.
    assert fused["score"] == pytest.approx(fused["raw_score"])


def test_the_real_user_recovers_after_a_mismatch(monkeypatch):
    seen = _run_rechecks(monkeypatch, [0.72, 0.30])
    assert seen[1][1]["reason"] == fusion.REASON_FACE_MISMATCH
    distance, fused, _dashboard = seen[2]
    assert distance == 0.30
    assert fused["reason"] != fusion.REASON_FACE_MISMATCH


def test_a_mismatch_is_logged_with_its_reason(monkeypatch, caplog):
    with caplog.at_level("INFO", logger=monitoring.logger.name):
        _run_rechecks(monkeypatch, [0.31, 0.72])
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("FACE_RECHECK")]
    assert "reason=median" in lines[0]
    assert "distance=0.7200" in lines[1] and "reason=mismatch" in lines[1]
    assert "samples=0" in lines[1]


# ── 2. GenConViT ───────────────────────────────────────────────────────────

def test_genconvit_is_lifted_after_a_recent_liveness_pass():
    adjusted, applied = fusion.liveness_adjusted_genconvit(0.4, 1.0, 0.95, 10.0)
    assert applied is True
    assert adjusted == pytest.approx(0.4 + 0.6 * 0.4)


def test_genconvit_lift_scales_with_liveness_confidence():
    adjusted, _ = fusion.liveness_adjusted_genconvit(0.4, 2 / 3, 0.95, 10.0)
    assert adjusted == pytest.approx(0.4 + 0.6 * 0.4 * 2 / 3)


@pytest.mark.parametrize("liveness, face, age", [
    (1.0, 0.95, 61.0),   # liveness pass too old
    (1.0, 0.70, 10.0),   # face match not high
    (None, 0.95, 10.0),  # no liveness evidence
    (1.0, 0.95, None),   # never passed
])
def test_genconvit_is_not_lifted_without_fresh_liveness_and_a_matching_face(
    liveness, face, age,
):
    assert fusion.liveness_adjusted_genconvit(0.4, liveness, face, age) == (0.4, False)


def test_strong_fake_evidence_still_wins():
    for raw in (0.0, 0.1, 0.19):
        adjusted, _ = fusion.liveness_adjusted_genconvit(raw, 1.0, 1.0, 0.0)
        assert raw <= adjusted <= 0.5


def test_liveness_pass_time_is_recorded():
    evidence = main._new_trust_evidence(0.3, gaze_passed=True)
    assert evidence["liveness_passed_at"] == pytest.approx(time.time(), abs=5)
    session = {"trust_evidence": {"liveness_outcomes": []}}
    main._record_liveness_outcome(session, False)
    assert session["trust_evidence"].get("liveness_passed_at") is None
    main._record_liveness_outcome(session, True)
    assert session["trust_evidence"]["liveness_passed_at"] == pytest.approx(time.time(), abs=5)


def test_pipeline_fuses_the_adjusted_genconvit_and_logs_it(monkeypatch, caplog):
    room_id = _room_with_members(("member-a", "Alice"))
    member = rooms.get_room(room_id)["members"]["member-a"]
    member["identity_verification_status"] = "verified"
    member["trust_evidence"] = {
        **_evidence(distance=0.2), "liveness_passed_at": time.time() - 5,
    }
    service = monitoring.LiveKitMonitoringService()
    monkeypatch.setattr(service.deepfake_worker, "advisory_consistency", lambda *_a: 0.4)

    async def run():
        pipeline = _fresh_pipeline(_room_monitor_in_loop(service, room_id), "member-a")
        with caplog.at_level("INFO", logger=monitoring.logger.name):
            fused = pipeline.verification()
        await service.close()
        return fused

    fused = asyncio.run(run())
    assert fused["signals"]["genconvit"]["value"] == pytest.approx(0.64)
    (line,) = [r.getMessage() for r in caplog.records
               if r.getMessage().startswith("GENCONVIT_SCORE")]
    assert "raw=0.400 adjusted=0.640 liveness_conf=1.00" in line
    assert "applied=True" in line


def test_monitoring_loggers_have_a_handler():
    # Without one, uvicorn drops their INFO lines (TRACK_RESOLUTION etc.).
    import logging
    for name in ("deepshield.livekit_monitoring", "deepfake.worker"):
        assert logging.getLogger(name).handlers
        assert logging.getLogger(name).getEffectiveLevel() <= logging.INFO


# ── 3. Behavioral ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("deviation, expected", [
    (0.0, 1.0), (0.3, 0.9), (0.45, 0.825), (0.6, 0.75), (0.8, 0.45), (1.0, 0.15),
])
def test_behavioral_score_curve(deviation, expected):
    assert fusion.behavioral_score(deviation) == pytest.approx(expected)


def test_typical_real_user_deviation_scores_075_to_09():
    for deviation in (0.3, 0.4, 0.5, 0.6):
        assert 0.75 <= fusion.behavioral_score(deviation, "low_risk") <= 0.9


def test_elevated_risk_is_capped():
    assert fusion.behavioral_score(0.3, "elevated_risk") == 0.5
    assert fusion.behavioral_score(None) is None


def test_condition_tolerance():
    assert adaptation.condition_tolerance(200, 120)[0] == 1.0
    assert adaptation.condition_tolerance(None, None)[0] == 1.0
    assert adaptation.condition_tolerance(60, 120)[0] == pytest.approx(1.5)
    assert adaptation.condition_tolerance(60, 20)[0] == pytest.approx(2.0)


def _baseline(ear=0.30, yaw=0.0):
    summary = lambda mean, std: {"mean": mean, "standard_deviation": std, "count": 50}  # noqa: E731
    return {
        "version": 1,
        "status": "established",
        "baseline": {
            "version": 1,
            "status": "established",
            "features": {
                "eye": {"normalized_ear": summary(ear, 0.02)},
                "mouth": {"mar": summary(0.10, 0.02)},
                "head_movement": {
                    "yaw_proxy": summary(yaw, 0.02),
                    "pitch_proxy": summary(0.0, 0.02),
                    "roll_degrees": summary(0.0, 2.0),
                },
                "blink": {},
            },
            "consistency": {},
        },
    }


def _live(ear=0.30, yaw=0.0, n=10):
    return {
        "ear": [ear] * n, "mar": [0.10] * n, "yaw": [yaw] * n,
        "pitch": [0.0] * n, "roll": [0.0] * n, "blink": {},
    }


_QUALITY = {
    "total_received_frames": 10, "valid_frames": 10, "invalid_frames": 0,
    "duplicate_frames": 0, "observation_duration_ms": 2000.0,
}


def test_tolerance_divides_each_feature_deviation():
    plain = assess_live_behaviour(
        _baseline(), _live(ear=0.27), _QUALITY,
        excluded_features=monitoring.LIVE_EXCLUDED_BEHAVIORAL_FEATURES,
    )
    widened = assess_live_behaviour(
        _baseline(), _live(ear=0.27), _QUALITY,
        excluded_features=monitoring.LIVE_EXCLUDED_BEHAVIORAL_FEATURES,
        tolerance=2.0,
    )
    ear_plain = plain["feature_details"]["eye.normalized_ear"]
    ear_wide = widened["feature_details"]["eye.normalized_ear"]
    assert ear_wide["raw_deviation"] == ear_plain["deviation"]
    assert ear_wide["deviation"] == pytest.approx(ear_plain["deviation"] / 2)
    assert widened["risk"] == pytest.approx(plain["risk"] / 2)


def test_adapter_moves_the_baseline_toward_the_trusted_call():
    adapter = adaptation.LiveBaselineAdapter(seconds=25, min_samples=10, weight=0.8)
    adapter.reset(0.0)
    measurement = {"ear": 0.25, "mar": 0.10, "head_pose": {"yaw": 0.05, "pitch": 0.0, "roll": 0.0}}
    for i in range(20):
        adapter.observe(i, measurement, trusted=True)
    adapter.observe(5.0, {"ear": 0.9}, trusted=False)   # ignored
    assert adapter.due(26.0)
    assert adapter.finish(_baseline()) == adaptation.ADAPTED
    features = adapter.baseline(None)["baseline"]["features"]
    assert features["eye"]["normalized_ear"]["mean"] == pytest.approx(0.26)
    assert features["head_movement"]["yaw_proxy"]["mean"] == pytest.approx(0.04)
    # Adapted against the call, the same live values deviate far less.
    before = assess_live_behaviour(_baseline(), _live(ear=0.25, yaw=0.05), _QUALITY,
                                   excluded_features=monitoring.LIVE_EXCLUDED_BEHAVIORAL_FEATURES)
    after = assess_live_behaviour(adapter.baseline(None), _live(ear=0.25, yaw=0.05), _QUALITY,
                                  excluded_features=monitoring.LIVE_EXCLUDED_BEHAVIORAL_FEATURES)
    assert after["risk"] < before["risk"] / 2


def test_adapter_without_trusted_frames_keeps_the_enrolled_baseline():
    adapter = adaptation.LiveBaselineAdapter(seconds=25, min_samples=10)
    adapter.reset(0.0)
    for i in range(20):
        adapter.observe(i, {"ear": 0.2}, trusted=False)
    assert adapter.finish(_baseline()) == adaptation.NOT_ADAPTED
    enrolled = _baseline()
    assert adapter.baseline(enrolled) is enrolled


def test_adapter_ignores_frames_after_the_window():
    adapter = adaptation.LiveBaselineAdapter(seconds=25, min_samples=1)
    adapter.reset(0.0)
    adapter.observe(30.0, {"ear": 0.2}, trusted=True)
    assert adapter.samples["ear"] == []


def test_pipeline_adapts_when_trusted_and_logs_it(monkeypatch, caplog):
    room_id = _room_with_members(("member-a", "Alice"))
    member = rooms.get_room(room_id)["members"]["member-a"]
    member["trust_evidence"] = _evidence(distance=0.2)
    snapshot_baseline = _baseline()["baseline"]
    baseline_load = {"status": "available", "reason_codes": [], "snapshot": {
        "profile_version": 1, "baseline_version": 1,
        "features": snapshot_baseline["features"], "consistency": {},
    }}
    service = monitoring.LiveKitMonitoringService()

    async def run():
        pipeline = _fresh_pipeline(_room_monitor_in_loop(service, room_id), "member-a")
        pipeline.baseline_load = baseline_load
        pipeline.baseline_adapter = adaptation.LiveBaselineAdapter(seconds=25, min_samples=10)
        pipeline.baseline_adapter.reset(0.0)
        measurement = {"ear": 0.25, "mar": 0.10,
                       "head_pose": {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}}
        with caplog.at_level("INFO", logger=monitoring.logger.name):
            for i in range(20):
                pipeline.note_behavioral_frame(float(i), measurement)
            pipeline.note_behavioral_frame(26.0, measurement)
        baseline = pipeline.risk_baseline()
        await service.close()
        return baseline

    baseline = asyncio.run(run())
    assert baseline["baseline"]["features"]["eye"]["normalized_ear"]["mean"] == pytest.approx(0.26)
    (line,) = [r.getMessage() for r in caplog.records
               if r.getMessage().startswith("BEHAVIORAL_BASELINE")]
    assert "status=adapted" in line and "ear:0.3000->0.2600(n=20)" in line


def test_pipeline_does_not_adapt_after_a_failed_liveness_check():
    room_id = _room_with_members(("member-a", "Alice"))
    member = rooms.get_room(room_id)["members"]["member-a"]
    member["trust_evidence"] = _evidence(distance=0.2, outcomes=(1.0, 0.0))
    service = monitoring.LiveKitMonitoringService()

    async def run():
        pipeline = _fresh_pipeline(_room_monitor_in_loop(service, room_id), "member-a")
        trusted = pipeline._baseline_trusted()
        await service.close()
        return trusted

    assert asyncio.run(run()) is False


def test_pipeline_maps_deviation_through_the_curve():
    room_id = _room_with_members(("member-a", "Alice"))
    member = rooms.get_room(room_id)["members"]["member-a"]
    member["identity_verification_status"] = "verified"
    member["trust_evidence"] = _evidence(distance=0.2)
    service = monitoring.LiveKitMonitoringService()

    async def run():
        pipeline = _fresh_pipeline(_room_monitor_in_loop(service, room_id), "member-a")
        pipeline.last_assessed_risk = {"status": "low_risk", "risk": 0.4}
        fused = pipeline.verification()
        await service.close()
        return fused

    fused = asyncio.run(run())
    assert fused["signals"]["behavioral"]["value"] == pytest.approx(0.85)


@pytest.mark.parametrize("face_count, reason", [(0, "face_not_found"), (2, "multiple_faces")])
def test_no_face_frames_are_not_behavioral_observations(monkeypatch, face_count, reason):
    from tests.test_livekit_monitoring import _landmarks
    frame = rtc.VideoFrame(32, 32, rtc.VideoBufferType.RGB24, bytes([100, 120, 140] * 32 * 32))
    monkeypatch.setattr(monitoring.cv_engine, "occlusion_frame_quality", lambda _f: True)
    monkeypatch.setattr(
        monitoring.cv_engine, "extract_landmarks_with_face_count",
        lambda _f: (_landmarks() if face_count else None, face_count),
    )
    state = {}
    result = monitoring.process_livekit_video_frame(
        frame, state, {"status": "unavailable"}, 1000.0, "track:1", "hash",
    )
    assert result["valid"] is False and result["reason"] == reason
    quality = sessions.snapshot_live_behavioral(state)["quality"]
    assert quality["total_received_frames"] == 0
    assert quality["invalid_frames"] == 0


def test_behavioral_score_is_logged_with_feature_contributions(caplog):
    room_id = _room_with_members(("member-a", "Alice"))
    service = monitoring.LiveKitMonitoringService()

    async def run():
        pipeline = _fresh_pipeline(_room_monitor_in_loop(service, room_id), "member-a")
        risk = assess_live_behaviour(
            _baseline(), _live(ear=0.27), _QUALITY,
            excluded_features=monitoring.LIVE_EXCLUDED_BEHAVIORAL_FEATURES, tolerance=1.5,
        )
        risk["conditions"] = {"face_px": 120.0, "face_luma": 80.0}
        with caplog.at_level("INFO", logger=monitoring.logger.name):
            pipeline.log_behavioral_score(risk, 0.0)
            pipeline.log_behavioral_score(risk, 1.0)   # rate-limited
        await service.close()

    asyncio.run(run())
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("BEHAVIORAL_SCORE")]
    assert len(lines) == 1
    line = lines[0]
    assert "deviation=" in line and "score=" in line and "baseline=enrolled" in line
    assert "tolerance=1.50 face_px=120 face_luma=80" in line
    assert "normalized_ear:" in line and "contributions=" in line
