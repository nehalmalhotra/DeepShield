"""Appearance plug-in point (step 6): interface, registry, weights (all 0 by
default), the optional users.appearance_features field, and proof that the
fused score is unchanged until a check is registered AND weighted."""
import asyncio
import os
import threading
from datetime import datetime, timezone

import pytest

import appearance
import api.main as main
import livekit_monitoring as monitoring
import verification_fusion as fusion
from appearance import registry
from appearance.stubs import NoopBaselineCheck, NoopConsistencyCheck
from tests.test_check_in_progress import _pipeline
from tests.test_livekit_monitoring import _room_monitor_in_loop, _room_with_members

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
SIGNALS = {"face_match": 0.8, "behavioral": 0.9, "genconvit": 0.7, "liveness": 1.0}


class FixedCheck(appearance.AppearanceCheck):
    def __init__(self, name="fixed", value=0.0, needs_baseline=False):
        self.name, self.value, self.needs_baseline = name, value, needs_baseline

    def extract(self, frames):
        return {"vector_or_data": [len(frames)], "quality": 0.75}

    def score(self, live_frames, baseline_entry):
        if callable(self.value):
            return self.value(live_frames, baseline_entry)
        return self.value


TEST_CHECKS = ("noop_baseline", "noop_consistency", "fixed", "base", "live")


@pytest.fixture(autouse=True)
def clean_registry(monkeypatch):
    for key in list(os.environ):
        if key.startswith("DEEPSHIELD_APPEARANCE_WEIGHT_"):
            monkeypatch.delenv(key)
    yield
    for name in TEST_CHECKS:
        registry.unregister(name)


def _fuse(signals):
    return fusion.fuse_verification("verified", signals, 20.0)


# ── defaults: nothing registered, nothing weighted ─────────────────────────

def test_by_default_appearance_is_off_everywhere():
    assert fusion.FUSION_WEIGHTS["appearance"] == 0.0
    assert appearance.registered_checks() == {}        # appearance/checks/ is empty
    assert appearance.any_enabled() is False
    assert appearance.appearance_score([{}], {}) is None


def test_the_fused_score_ignores_appearance_at_weight_zero():
    before = _fuse(SIGNALS)
    for value in (None, 0.0, 0.5, 1.0):
        after = _fuse({**SIGNALS, "appearance": value})
        assert after["score"] == before["score"]
        assert after["status"] == before["status"]
        assert after["available_weight"] == before["available_weight"]
        assert "appearance" not in after["signals_used"]


def test_the_noop_stubs_leave_the_fused_score_unchanged(monkeypatch):
    appearance.register(NoopBaselineCheck)
    appearance.register(NoopConsistencyCheck())
    monkeypatch.setenv("DEEPSHIELD_APPEARANCE_WEIGHT_NOOP_BASELINE", "1")
    monkeypatch.setenv("DEEPSHIELD_APPEARANCE_WEIGHT_NOOP_CONSISTENCY", "1")
    assert appearance.any_enabled() is True
    features = {"noop_baseline": {"version": 1, "vector_or_data": [], "quality": 1.0,
                                  "captured_at": NOW}}
    score = appearance.appearance_score([{"image_bgr": None, "landmarks": None,
                                          "timestamp": 0.0}], features)
    assert score is None
    weights = {**fusion.FUSION_WEIGHTS, "appearance": 0.2}
    assert fusion.fuse_verification("verified", {**SIGNALS, "appearance": score}, 20.0,
                                    weights=weights)["score"] == _fuse(SIGNALS)["score"]
    assert appearance.build_appearance_features([{}], captured_at=NOW) == {}


def test_a_check_changes_the_score_only_with_both_weights(monkeypatch):
    appearance.register(FixedCheck(value=0.0))
    assert appearance.appearance_score([{}], {}) is None               # check weight 0
    monkeypatch.setenv("DEEPSHIELD_APPEARANCE_WEIGHT_FIXED", "0.5")
    assert appearance.appearance_score([{}], {}) == 0.0
    assert _fuse({**SIGNALS, "appearance": 0.0})["score"] == _fuse(SIGNALS)["score"]
    weights = {**fusion.FUSION_WEIGHTS, "appearance": 0.2}
    lowered = fusion.fuse_verification("verified", {**SIGNALS, "appearance": 0.0}, 20.0,
                                       weights=weights)
    assert lowered["score"] < _fuse(SIGNALS)["score"]


# ── the user field: optional, legacy users load ────────────────────────────

def test_legacy_users_load_with_no_appearance_features():
    assert appearance.load_appearance_features({"face_encoding": [0.0] * 128}) == {}
    assert appearance.load_appearance_features({"appearance_features": None}) == {}
    assert appearance.load_appearance_features({"appearance_features": "junk"}) == {}
    assert appearance.load_appearance_features(None) == {}


def test_malformed_entries_are_dropped_and_good_ones_kept():
    good = {"version": 1, "vector_or_data": [0.1], "quality": 0.9, "captured_at": NOW}
    features = appearance.load_appearance_features({"appearance_features": {
        "hairline": good,
        "no_quality": {**good, "quality": None},
        "bad_quality": {**good, "quality": 1.5},
        "no_time": {**good, "captured_at": "yesterday"},
        "no_data": {k: v for k, v in good.items() if k != "vector_or_data"},
    }})
    assert features == {"hairline": good}


def test_baseline_checks_extract_entries_and_skip_users_without_one(monkeypatch):
    base = FixedCheck(name="base", value=lambda _f, entry: entry["quality"], needs_baseline=True)
    live = FixedCheck(name="live", value=0.2)
    appearance.register(base)
    appearance.register(live)
    features = appearance.build_appearance_features([{}, {}], captured_at=NOW)
    assert features == {"base": {"version": 1, "vector_or_data": [2], "quality": 0.75,
                                 "captured_at": NOW}}        # consistency checks store nothing
    monkeypatch.setenv("DEEPSHIELD_APPEARANCE_WEIGHT_BASE", "0.75")
    monkeypatch.setenv("DEEPSHIELD_APPEARANCE_WEIGHT_LIVE", "0.25")
    assert appearance.appearance_score([{}], features) == pytest.approx(0.75 * 0.75 + 0.25 * 0.2)
    # A legacy user: the baseline check is skipped, the consistency check runs.
    assert appearance.appearance_score([{}], {}) == pytest.approx(0.2)


# ── registry and robustness ────────────────────────────────────────────────

def test_register_validates_checks():
    with pytest.raises(TypeError):
        appearance.register(object())
    with pytest.raises(ValueError):
        appearance.register(FixedCheck(name="Hair-Line"))
    appearance.register(FixedCheck(name="fixed"))
    with pytest.raises(ValueError):
        appearance.register(NoopConsistencyCheck.__new__(type(
            "Other", (NoopConsistencyCheck,), {"name": "fixed"},
        )))


def test_a_failing_or_out_of_range_check_counts_as_unable_to_judge(monkeypatch):
    def boom(_frames, _entry):
        raise RuntimeError("model missing")

    appearance.register(FixedCheck(name="fixed", value=boom))
    appearance.register(FixedCheck(name="live", value=1.7))
    monkeypatch.setenv("DEEPSHIELD_APPEARANCE_WEIGHT_FIXED", "1")
    monkeypatch.setenv("DEEPSHIELD_APPEARANCE_WEIGHT_LIVE", "1")
    assert appearance.appearance_score([{}], {}) is None


def test_a_bad_weight_is_a_startup_error(monkeypatch):
    monkeypatch.setenv("DEEPSHIELD_APPEARANCE_WEIGHT_FIXED", "2")
    with pytest.raises(RuntimeError, match="between 0 and 1"):
        appearance.check_weight("fixed")


# ── wiring: enrollment and the LiveKit monitor ─────────────────────────────

def test_enrollment_keeps_nothing_while_no_baseline_check_exists():
    session = {"behavioral_lock": threading.RLock()}
    main._keep_appearance_samples(session, 0, ["frame"], [None], [0.0], [0])
    assert "appearance_samples" not in session
    assert main._enrollment_appearance_features(session, NOW) == {}


def test_enrollment_builds_features_from_the_kept_frames():
    appearance.register(FixedCheck(name="base", needs_baseline=True))
    session = {"behavioral_lock": threading.RLock()}
    main._keep_appearance_samples(session, 0, ["a", "b", "c", "d"], [None] * 4,
                                  [0.0, 100.0, 200.0, 300.0], [0, 1, 2, 3])
    main._keep_appearance_samples(session, 1, ["e"], [None], [0.0], [0])
    assert [len(session["appearance_samples"][i]) for i in (0, 1)] == [
        main.APPEARANCE_ENROLLMENT_FRAMES_PER_STEP, 1,
    ]
    features = main._enrollment_appearance_features(session, NOW)
    assert features["base"]["vector_or_data"] == [main.APPEARANCE_ENROLLMENT_FRAMES_PER_STEP + 1]


def test_the_monitor_pipeline_is_unchanged_by_default():
    room_id = _room_with_members(("member-a", "Alice"))
    service = monitoring.LiveKitMonitoringService()

    async def run():
        pipeline, _member = _pipeline(_room_monitor_in_loop(service, room_id))
        assert pipeline.appearance_features == {}
        assert pipeline.appearance_due(monitoring.time.monotonic()) is False
        before = pipeline.verification()
        pipeline.appearance_score = 0.0             # even a worst-case value
        after = pipeline.verification()
        assert after["score"] == before["score"] and after["status"] == before["status"]
        assert after["signals"]["appearance"]["weight"] == 0.0
        assert "appearance" not in pipeline.summary()["trust_dashboard"]["signals"]
        await service.close()

    asyncio.run(run())
