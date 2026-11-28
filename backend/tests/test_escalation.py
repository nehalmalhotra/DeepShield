"""Unavailable visual detection must not assign a traffic-light state."""
from escalation import (
    GREEN,
    HIGH_THRESHOLD,
    LOW_THRESHOLD,
    RED,
    UNKNOWN,
    YELLOW,
    EscalationTracker,
)


def _available_score(value):
    return {"status": "available", "score": value, "signals": {}}


def test_starts_unknown_until_a_detector_result_arrives():
    assert EscalationTracker().state == UNKNOWN


def test_unavailable_or_missing_scores_remain_unknown():
    tracker = EscalationTracker()

    assert tracker.feed_score({"status": "not_implemented", "score": None}) == UNKNOWN
    assert tracker.feed_score({"status": "unavailable", "score": 0.95}) == UNKNOWN
    assert tracker.feed_score({"score": 0.95}) == UNKNOWN


def test_non_finite_and_boolean_scores_remain_unknown():
    tracker = EscalationTracker()

    assert tracker.feed_score(_available_score(float("nan"))) == UNKNOWN
    assert tracker.feed_score(_available_score(float("inf"))) == UNKNOWN
    assert tracker.feed_score(_available_score(True)) == UNKNOWN


def test_explicit_available_scores_follow_the_detector_policy():
    tracker = EscalationTracker()

    assert tracker.feed_score(_available_score(HIGH_THRESHOLD)) == GREEN
    assert tracker.feed_score(
        _available_score((HIGH_THRESHOLD + LOW_THRESHOLD) / 2)
    ) == YELLOW
    assert tracker.feed_score(_available_score(LOW_THRESHOLD - 0.1)) == RED


def test_thresholds_are_named_constants():
    assert isinstance(HIGH_THRESHOLD, float)
    assert isinstance(LOW_THRESHOLD, float)
    assert LOW_THRESHOLD < HIGH_THRESHOLD
