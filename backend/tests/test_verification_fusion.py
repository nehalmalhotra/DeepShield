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
                (0.30 * 0.9 + 0.35 * 0.9 + 0.20 * 1.0) / 0.85
            )
            assert fused["signals_used"] == ["behavioral", "face_match", "liveness"]

            # A too-old assessment is no longer available: face + liveness
            # alone (0.50) do not decide.
            pipeline.last_assessed_monotonic = now - 60.0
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
