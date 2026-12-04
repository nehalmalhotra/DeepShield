import asyncio
import math

import pytest

import livekit_monitoring as monitoring
import rooms
import verification_fusion as fusion

from tests.test_livekit_monitoring import _room_with_members


WEIGHTS = {"behavioral": 0.8, "genconvit": 0.2}


def _fuse(identity="verified", signals=None, elapsed=20.0, **kwargs):
    return fusion.fuse_verification(
        identity,
        signals if signals is not None else {"behavioral": 0.9, "genconvit": 0.9},
        elapsed,
        weights=WEIGHTS,
        min_available_weight=0.5,
        verified_min_score=0.5,
        window_seconds=15.0,
        **kwargs,
    )


# ── identity gate ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("identity", ["incomplete", "unavailable", None, "VERIFIED"])
def test_identity_gate_is_unverified_without_computing_a_score(identity):
    result = _fuse(identity=identity, signals={"behavioral": 1.0, "genconvit": 1.0})

    assert result["status"] == "unverified"
    assert result["reason"] == "identity_not_verified"
    assert result["score"] is None


def test_identity_gate_applies_even_before_the_window_closes():
    assert _fuse(identity="incomplete", elapsed=0.0)["status"] == "unverified"


# ── renormalization over available signals ───────────────────────────────

def test_weights_renormalize_over_present_signals_only():
    only_behavioral = _fuse(signals={"behavioral": 0.9, "genconvit": None})
    assert only_behavioral["score"] == pytest.approx(0.9)  # not 0.8 * 0.9
    assert only_behavioral["available_weight"] == pytest.approx(0.8)
    assert only_behavioral["signals_used"] == ["behavioral"]

    both = _fuse(signals={"behavioral": 0.9, "genconvit": 0.4})
    assert both["score"] == pytest.approx((0.8 * 0.9 + 0.2 * 0.4) / 1.0)


def test_missing_signal_is_never_treated_as_zero_or_one():
    missing = _fuse(signals={"behavioral": 0.6})
    as_zero = _fuse(signals={"behavioral": 0.6, "genconvit": 0.0})
    as_one = _fuse(signals={"behavioral": 0.6, "genconvit": 1.0})

    assert missing["score"] == pytest.approx(0.6)
    assert as_zero["score"] != pytest.approx(missing["score"])
    assert as_one["score"] != pytest.approx(missing["score"])


@pytest.mark.parametrize("bad", [math.nan, math.inf, -0.1, 1.5, "0.9", object()])
def test_invalid_signal_values_count_as_missing(bad):
    result = _fuse(signals={"behavioral": 0.9, "genconvit": bad})
    if isinstance(bad, str):
        # A numeric string is still a finite unit value.
        assert result["signals_used"] == ["behavioral", "genconvit"]
    else:
        assert result["signals_used"] == ["behavioral"]
        assert result["score"] == pytest.approx(0.9)


def test_low_behavioral_consistency_is_unverified():
    result = _fuse(signals={"behavioral": 0.3, "genconvit": None})
    assert result["status"] == "unverified"
    assert result["reason"] == "fused_score_below_threshold"


def test_passing_score_is_verified():
    result = _fuse()
    assert result["status"] == "verified"
    assert result["reason"] == "fused_score_passed"


# ── CHECKING ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("elapsed", [None, 0.0, 14.9, -1.0, math.nan])
def test_checking_until_the_window_is_done(elapsed):
    result = _fuse(elapsed=elapsed)
    assert result["status"] == "checking"
    assert result["reason"] == "verification_window_open"
    assert result["score"] is None


@pytest.mark.parametrize(
    "signals",
    [{}, {"behavioral": None, "genconvit": None}, {"genconvit": 0.99}],
)
def test_checking_when_available_weight_is_below_the_minimum(signals):
    result = _fuse(signals=signals)
    assert result["status"] == "checking"
    assert result["reason"] == "insufficient_signals"
    assert result["score"] is None


def test_defaults_live_in_one_config_module():
    assert fusion.FUSION_WEIGHTS["behavioral"] > fusion.FUSION_WEIGHTS["genconvit"]
    # GenConViT alone can never reach the minimum weight.
    assert fusion.FUSION_WEIGHTS["genconvit"] < fusion.FUSION_MIN_AVAILABLE_WEIGHT
    assert fusion.VERIFICATION_WINDOW_SECONDS == pytest.approx(15.0)


def test_public_result_never_carries_the_score():
    assert fusion.public_result(_fuse()) == {
        "status": "verified",
        "reason": "fused_score_passed",
    }


# ── monitoring integration ────────────────────────────────────────────────

def test_sanitized_event_carries_only_status_and_reason():
    room_id = "ROOM01"
    event = monitoring._empty_summary(room_id, "member-a")
    event["verification_result"] = {
        "status": "verified",
        "reason": "fused_score_passed",
        "score": 0.93,
        "weights": WEIGHTS,
    }
    sanitized = monitoring._sanitize_summary(event, room_id, "member-a")
    assert sanitized["verification_result"] == {
        "status": "verified",
        "reason": "fused_score_passed",
    }

    event["verification_result"] = {"status": "GREEN", "reason": "x" * 500}
    sanitized = monitoring._sanitize_summary(event, room_id, "member-a")
    assert sanitized["verification_result"]["status"] == "checking"
    assert sanitized["verification_result"]["reason"] == "insufficient_signals"


def test_empty_summary_applies_the_identity_gate():
    unverified = monitoring._empty_summary(
        "ROOM01", "member-a", {"identity_verification_status": "incomplete"}
    )
    verified = monitoring._empty_summary(
        "ROOM01", "member-a", {"identity_verification_status": "verified"}
    )
    assert unverified["verification_result"]["status"] == "unverified"
    assert verified["verification_result"]["status"] == "checking"


def test_pipeline_fuses_a_recent_assessment_after_the_window(caplog):
    async def run():
        room_id = _room_with_members(("member-a", "Alice"))
        service = monitoring.LiveKitMonitoringService()
        try:
            monitor = monitoring.RoomMonitor(service, room_id)
            pipeline = monitoring.ParticipantPipeline(
                monitor,
                "member-a",
                rooms.get_room(room_id)["members"]["member-a"],
                "established",
                {"status": "available", "snapshot": None, "reason_codes": []},
            )
            now = monitoring.time.monotonic()

            # No track yet: the window has not started.
            assert pipeline.summary()["verification_result"]["status"] == "checking"

            pipeline.track_started_monotonic = now - 20.0
            assert pipeline.verification()["reason"] == "insufficient_signals"

            pipeline.last_assessed_risk = {"status": "low_risk", "risk": 0.1}
            pipeline.last_assessed_monotonic = now
            # Behavioral alone (0.35) is below the minimum available weight.
            assert pipeline.verification()["reason"] == "insufficient_signals"

            pipeline.member["trust_evidence"] = {
                "face_distance": 0.06, "face_threshold": 0.6,
                "liveness_outcomes": [1.0],
            }
            fused = pipeline.verification()
            assert fused["status"] == "verified"
            # GenConViT unavailable: renormalized over face, behavioral, liveness.
            assert fused["score"] == pytest.approx(
                (
                    0.30 * fusion.face_match_score(0.06, 0.6)
                    + 0.35 * fusion.behavioral_score(0.1, "low_risk")
                    + 0.20 * 1.0
                ) / 0.85
            )
            assert fused["signals_used"] == ["behavioral", "face_match", "liveness"]

            # A stale assessment is missing data, not a failure: its last
            # value is held for SIGNAL_HOLD_SECONDS.
            pipeline.last_assessed_monotonic = now - 60.0
            held = pipeline.verification()
            assert held["status"] == "verified"
            assert "behavioral" in held["signals_used"]

            # Past the hold the signal is gone: face + liveness alone (0.50)
            # do not decide, but the verdict itself is still held...
            value, _at = pipeline.held_signals["behavioral"]
            pipeline.held_signals["behavioral"] = (
                value, monitoring.time.monotonic() - monitoring.SIGNAL_HOLD_SECONDS - 1
            )
            gap = pipeline.verification()
            assert gap["status"] == "verified" and gap.get("held") is True
            # ...and only after nothing fresh for the verdict hold: checking.
            pipeline.held_signals["behavioral"] = (
                value, monitoring.time.monotonic() - monitoring.SIGNAL_HOLD_SECONDS - 1
            )
            pipeline.score_stabilizer.last_at -= fusion.FUSION_VERDICT_HOLD_SECONDS + 1
            assert pipeline.verification()["status"] == "checking"
        finally:
            await service.close()

    asyncio.run(run())


# ── CHECKING must end ─────────────────────────────────────────────────────

@pytest.mark.parametrize("reason", ["ID_MISMATCH", "NO_BASELINE", "BASELINE_PROVISIONAL"])
def test_no_usable_baseline_is_unverified_once_the_window_closes(reason):
    after = _fuse(signals={"behavioral": None, "genconvit": 0.99}, baseline_unavailable_reason=reason)
    during = _fuse(
        signals={"behavioral": None, "genconvit": 0.99},
        elapsed=5.0,
        baseline_unavailable_reason=reason,
    )

    assert after["status"] == "unverified"
    assert after["reason"] == reason
    assert after["score"] is None
    assert during["status"] == "checking"
    assert during["reason"] == "verification_window_open"


def test_identity_gate_still_comes_first():
    result = _fuse(identity="incomplete", baseline_unavailable_reason="NO_BASELINE")
    assert result["reason"] == "identity_not_verified"


def test_checking_after_the_window_only_for_a_shortfall_with_a_baseline():
    result = _fuse(signals={"behavioral": None, "genconvit": None})
    assert result["status"] == "checking"
    assert result["reason"] == "insufficient_signals"


@pytest.mark.parametrize(
    "baseline_status, user_found, expected",
    [
        ("provisional", True, "BASELINE_PROVISIONAL"),
        ("missing", True, "NO_BASELINE"),
        ("missing", False, "ID_MISMATCH"),
    ],
)
def test_pipeline_ends_checking_without_a_usable_baseline(baseline_status, user_found, expected):
    async def run():
        room_id = _room_with_members(("member-a", "Alice"))
        service = monitoring.LiveKitMonitoringService()
        try:
            pipeline = monitoring.ParticipantPipeline(
                monitoring.RoomMonitor(service, room_id),
                "member-a",
                rooms.get_room(room_id)["members"]["member-a"],
                baseline_status,
                {"status": "unavailable", "snapshot": None, "reason_codes": []},
                user_found=user_found,
            )
            pipeline.track_started_monotonic = monitoring.time.monotonic() - 3.0
            assert pipeline.summary()["verification_result"]["status"] == "checking"

            pipeline.track_started_monotonic = monitoring.time.monotonic() - 20.0
            summary = pipeline.summary()
            assert summary["verification_result"] == {
                "status": "unverified",
                "reason": expected,
            }
            # The sanitizer accepts the new reasons.
            sanitized = monitoring._sanitize_summary(summary, room_id, "member-a")
            assert sanitized["verification_result"]["reason"] == expected
        finally:
            await service.close()

    asyncio.run(run())


# ── debug detail (?debug=1 panel) ──────────────────────────────────────────

def test_debug_result_reports_score_weight_and_each_contribution():
    fused = _fuse(signals={"behavioral": 0.9, "genconvit": 0.5})
    debug = fusion.debug_result(fused, ["too_few_sessions"])

    assert debug["score"] == pytest.approx(0.82)
    assert debug["available_weight"] == pytest.approx(1.0)
    assert debug["signals"]["behavioral"] == {
        "value": 0.9, "weight": 0.8, "contribution": pytest.approx(0.72),
    }
    assert debug["signals"]["genconvit"]["contribution"] == pytest.approx(0.1)
    assert sum(s["contribution"] for s in debug["signals"].values()) == pytest.approx(
        debug["score"]
    )
    assert debug["baseline_detail"] == ["too_few_sessions"]
    assert debug["verified_min_score"] == fusion.FUSION_VERIFIED_MIN_SCORE
    assert debug["min_available_weight"] == fusion.FUSION_MIN_AVAILABLE_WEIGHT


def test_debug_result_has_no_contributions_without_a_score():
    fused = _fuse(signals={"behavioral": None, "genconvit": 0.5})
    debug = fusion.debug_result(fused)
    assert debug["score"] is None
    assert debug["available_weight"] == pytest.approx(0.2)
    assert debug["signals"]["behavioral"]["value"] is None
    assert all(s["contribution"] is None for s in debug["signals"].values())


@pytest.mark.parametrize("environ, expected", [
    ({"APP_ENV": "development"}, True),
    ({"APP_ENV": "production"}, False),
    ({}, False),
    ({"APP_ENV": "development", "DEEPSHIELD_VERIFICATION_DEBUG": "false"}, False),
    ({"APP_ENV": "production", "DEEPSHIELD_VERIFICATION_DEBUG": "true"}, True),
])
def test_debug_detail_leaves_the_server_only_when_enabled(environ, expected):
    assert fusion.debug_enabled(environ) is expected


# ── smoothing + hysteresis (ScoreStabilizer) ───────────────────────────────

def _stabilizer(margin=0.05, smoothing_seconds=10.0, hold_seconds=30.0):
    return fusion.ScoreStabilizer(
        margin=margin, smoothing_seconds=smoothing_seconds, verified_min_score=0.5,
        hold_seconds=hold_seconds,
    )


def _scored(raw):
    # Both signals equal, so the fused raw score is exactly ``raw``.
    return _fuse(signals={"behavioral": raw, "genconvit": raw})


def _feed(stabilizer, raws, start=0.0, step=1.0):
    return [
        stabilizer.apply(_scored(raw), start + index * step)
        for index, raw in enumerate(raws)
    ]


def test_oscillation_around_the_threshold_does_not_flip_the_state():
    stabilizer = _stabilizer()
    # Establish VERIFIED clearly, then hover across 0.5 the way the
    # 22FEVJ call did (0.47..0.55 every second).
    settled = _feed(stabilizer, [0.7] * 20)
    assert settled[-1]["status"] == "verified"

    hover = _feed(stabilizer, [0.47, 0.55, 0.48, 0.53, 0.46, 0.54] * 10, start=20.0)
    raw_statuses = {_scored(r["raw_score"])["status"] for r in hover}
    assert raw_statuses == {"verified", "unverified"}  # the raw score would flip
    assert {r["status"] for r in hover} == {"verified"}
    assert {r["reason"] for r in hover} == {"fused_score_passed"}


def test_hovering_from_the_start_stays_unverified_until_the_upper_edge():
    stabilizer = _stabilizer()
    hover = _feed(stabilizer, [0.47, 0.53] * 15)
    assert {r["status"] for r in hover} == {"unverified"}

    rise = _feed(stabilizer, [0.8] * 30, start=30.0)
    assert rise[0]["status"] == "unverified"  # one sample does not decide
    assert rise[-1]["status"] == "verified"


def test_a_sustained_drop_does_flip_the_state():
    stabilizer = _stabilizer()
    _feed(stabilizer, [0.75] * 20)
    drop = _feed(stabilizer, [0.3] * 30, start=20.0)

    statuses = [r["status"] for r in drop]
    assert statuses[0] == "verified"
    assert statuses[-1] == "unverified"
    assert drop[-1]["reason"] == "fused_score_below_threshold"
    flipped_at = statuses.index("unverified")
    # The smoothed score, not the raw one, crossed threshold - margin.
    assert drop[flipped_at]["score"] <= 0.45 < drop[flipped_at - 1]["score"]
    assert drop[flipped_at]["raw_score"] == pytest.approx(0.3)
    # 10 s time constant, 0.75 -> 0.3: about 8 s, not instant, not forever.
    assert 4 <= flipped_at <= 12


@pytest.mark.parametrize("override, reason", [
    ({"liveness_failed": True}, "liveness_challenge_failed"),
    ({"join_face_mismatch": True}, "face_mismatch"),
])
def test_liveness_failure_and_face_mismatch_override_immediately(override, reason):
    stabilizer = _stabilizer()
    _feed(stabilizer, [0.95] * 30)

    failed = stabilizer.apply(
        _fuse(signals={"behavioral": 0.95, "genconvit": 0.95}, **override), 30.0
    )
    assert failed["status"] == "unverified"
    assert failed["reason"] == reason
    assert failed["score"] is None

    # The override also resets the state: verification must be re-earned
    # and is not carried over from before the failure.
    after = stabilizer.apply(_scored(0.52), 31.0)
    assert after["status"] == "unverified"
    assert after["score"] == pytest.approx(0.52)


def test_a_short_data_gap_keeps_the_verdict():
    stabilizer = _stabilizer()
    _feed(stabilizer, [0.8] * 20)
    missing = _fuse(signals={"behavioral": None, "genconvit": None})
    assert missing["reason"] == "insufficient_signals"
    gap = stabilizer.apply(missing, 20.0)
    # Missing data never turns verified into checking or unverified...
    assert gap["status"] == "verified" and gap["held"] is True
    assert gap["score"] == pytest.approx(stabilizer.smoothed)
    assert stabilizer.apply(_scored(0.5), 21.0)["status"] == "verified"


def test_a_long_data_gap_goes_back_to_checking():
    stabilizer = _stabilizer(hold_seconds=30.0)
    _feed(stabilizer, [0.8] * 20)  # last scored at t=19
    missing = _fuse(signals={"behavioral": None, "genconvit": None})
    assert stabilizer.apply(missing, 49.0)["status"] == "verified"  # 30 s
    late = stabilizer.apply(missing, 49.5)
    assert late["status"] == "checking" and "held" not in late
    assert stabilizer.status is None  # it has to be earned again


def test_a_failed_check_is_not_held():
    stabilizer = _stabilizer()
    _feed(stabilizer, [0.8] * 20)
    failed = stabilizer.apply(_fuse(liveness_failed=True), 20.0)
    assert failed["status"] == "unverified"


def test_zero_smoothing_and_margin_match_the_plain_threshold():
    stabilizer = _stabilizer(margin=0.0, smoothing_seconds=0.0)
    for index, raw in enumerate([0.49, 0.51, 0.3, 0.9, 0.5]):
        result = stabilizer.apply(_scored(raw), float(index))
        assert result["status"] == _scored(raw)["status"]
        assert result["score"] == pytest.approx(raw)


def _load_fusion_module(monkeypatch, **environ):
    import importlib.util
    for name, value in environ.items():
        monkeypatch.setenv(name, value)
    spec = importlib.util.spec_from_file_location(
        "verification_fusion_settings_probe", fusion.__file__
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_hysteresis_settings_have_defaults(monkeypatch):
    monkeypatch.delenv("DEEPSHIELD_FUSION_HYSTERESIS_MARGIN", raising=False)
    monkeypatch.delenv("DEEPSHIELD_FUSION_SMOOTHING_SECONDS", raising=False)
    module = _load_fusion_module(monkeypatch)
    assert module.FUSION_HYSTERESIS_MARGIN == pytest.approx(0.05)
    assert module.FUSION_SMOOTHING_SECONDS == pytest.approx(10.0)
    configured = _load_fusion_module(
        monkeypatch,
        DEEPSHIELD_FUSION_HYSTERESIS_MARGIN="0.1",
        DEEPSHIELD_FUSION_SMOOTHING_SECONDS="0",
    )
    assert configured.FUSION_HYSTERESIS_MARGIN == pytest.approx(0.1)
    assert configured.FUSION_SMOOTHING_SECONDS == 0.0


@pytest.mark.parametrize("environ, message", [
    ({"DEEPSHIELD_FUSION_HYSTERESIS_MARGIN": "abc"}, "must be a number"),
    ({"DEEPSHIELD_FUSION_HYSTERESIS_MARGIN": "-0.01"}, "between"),
    ({"DEEPSHIELD_FUSION_HYSTERESIS_MARGIN": "nan"}, "between"),
    ({"DEEPSHIELD_FUSION_SMOOTHING_SECONDS": "-1"}, "between"),
    ({"DEEPSHIELD_FUSION_SMOOTHING_SECONDS": "500"}, "between"),
    # 0.9 + 0.2 > 1: nobody could ever become verified.
    ({"DEEPSHIELD_BADGE_YELLOW_MIN": "0.9", "DEEPSHIELD_BADGE_GREEN_MIN": "0.95",
      "DEEPSHIELD_FUSION_HYSTERESIS_MARGIN": "0.2"}, "HYSTERESIS_MARGIN"),
    # 0.1 - 0.2 < 0: nobody could ever drop to unverified.
    ({"DEEPSHIELD_BADGE_YELLOW_MIN": "0.1",
      "DEEPSHIELD_FUSION_HYSTERESIS_MARGIN": "0.2"}, "HYSTERESIS_MARGIN"),
])
def test_invalid_hysteresis_settings_fail_at_startup(monkeypatch, environ, message):
    with pytest.raises(RuntimeError, match=message):
        _load_fusion_module(monkeypatch, **environ)


# ── behavioral signal without a usable baseline ───────────────────────────

def test_a_missing_behavioral_signal_is_excluded_not_scored_neutral():
    weights = {"face_match": 0.30, "behavioral": 0.35, "genconvit": 0.15, "liveness": 0.20}
    others = {"face_match": 0.45, "genconvit": 0.48, "liveness": 1.0}
    kwargs = dict(weights=weights, min_available_weight=0.55,
                  verified_min_score=0.5, window_seconds=15.0)

    excluded = fusion.fuse_verification("verified", {**others, "behavioral": None}, 20.0, **kwargs)
    neutral = fusion.fuse_verification("verified", {**others, "behavioral": 0.5}, 20.0, **kwargs)

    assert "behavioral" not in excluded["signals_used"]
    assert excluded["available_weight"] == pytest.approx(0.65)
    assert excluded["signals"]["behavioral"]["contribution"] is None
    expected = (0.30 * 0.45 + 0.15 * 0.48 + 0.20 * 1.0) / 0.65
    assert excluded["score"] == pytest.approx(expected)
    assert excluded["score"] != pytest.approx(neutral["score"])


def _pipeline(service, room_id, baseline_status):
    return monitoring.ParticipantPipeline(
        monitoring.RoomMonitor(service, room_id),
        "member-a",
        rooms.get_room(room_id)["members"]["member-a"],
        baseline_status,
        {"status": "available", "snapshot": None, "reason_codes": []},
    )


@pytest.mark.parametrize("baseline_status", ["provisional", "missing", "unavailable"])
def test_pipeline_never_feeds_behavioral_without_an_established_baseline(baseline_status):
    async def run():
        room_id = _room_with_members(("member-a", "Alice"))
        service = monitoring.LiveKitMonitoringService()
        try:
            pipeline = _pipeline(service, room_id, baseline_status)
            now = monitoring.time.monotonic()
            pipeline.track_started_monotonic = now - 20.0
            # Even a (stray) fresh assessment must not be used.
            pipeline.last_assessed_risk = {"status": "low_risk", "risk": 0.5}
            pipeline.last_assessed_monotonic = now
            fused = pipeline.verification()
            assert fused["signals"]["behavioral"]["value"] is None
            assert "behavioral" not in fused["signals_used"]
        finally:
            await service.close()

    asyncio.run(run())


def test_pipeline_stabilizes_and_logs_raw_and_smoothed_scores(caplog):
    async def run():
        room_id = _room_with_members(("member-a", "Alice"))
        service = monitoring.LiveKitMonitoringService()
        try:
            pipeline = _pipeline(service, room_id, "established")
            now = monitoring.time.monotonic()
            pipeline.track_started_monotonic = now - 20.0
            pipeline.member["trust_evidence"] = {
                "face_distance": 0.06, "face_threshold": 0.6,
                "liveness_outcomes": [1.0],
            }
            pipeline.last_assessed_risk = {"status": "low_risk", "risk": 0.1}
            pipeline.last_assessed_monotonic = now
            with caplog.at_level("WARNING", logger=monitoring.logger.name):
                fused = pipeline.verification()
            assert fused["status"] == "verified"
            assert fused["raw_score"] == pytest.approx(fused["score"])
            (line,) = [
                r.getMessage() for r in caplog.records
                if r.getMessage().startswith("Verification result")
            ]
            assert "status=verified previous=none reason=fused_score_passed" in line
            assert f"raw_score={fused['raw_score']:.3f}" in line
            assert f"smoothed_score={fused['score']:.3f}" in line

            # A failed liveness check: unverified at once, despite the
            # high smoothed score just before.
            caplog.clear()
            pipeline.member["trust_evidence"]["liveness_outcomes"] = [1.0, 0.0]
            with caplog.at_level("WARNING", logger=monitoring.logger.name):
                failed = pipeline.verification()
            assert failed["status"] == "unverified"
            assert failed["reason"] == "liveness_challenge_failed"
            assert any(
                "status=unverified previous=verified reason=liveness_challenge_failed "
                "raw_score=N/A smoothed_score=N/A" in r.getMessage()
                for r in caplog.records
            )
        finally:
            await service.close()

    asyncio.run(run())
