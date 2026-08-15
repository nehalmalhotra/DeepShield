"""Unit tests for EscalationTracker — pure state machine, no camera/network."""
from escalation import GREEN, HIGH_THRESHOLD, LOW_THRESHOLD, RED, YELLOW, EscalationTracker


def _score(value):
    return {"score": value, "signals": {}, "state": "n/a"}


def test_starts_green():
    tracker = EscalationTracker()
    assert tracker.state == GREEN


def test_high_score_stays_green():
    tracker = EscalationTracker()
    assert tracker.feed_score(_score(HIGH_THRESHOLD)) == GREEN
    assert tracker.feed_score(_score(0.99)) == GREEN


def test_mid_score_goes_yellow_and_flags_challenge():
    tracker = EscalationTracker()
    state = tracker.feed_score(_score((HIGH_THRESHOLD + LOW_THRESHOLD) / 2))
    assert state == YELLOW
    assert tracker.challenge_pending is True


def test_low_score_goes_red_directly():
    tracker = EscalationTracker()
    state = tracker.feed_score(_score(LOW_THRESHOLD - 0.1))
    assert state == RED


def test_low_score_from_yellow_goes_red():
    tracker = EscalationTracker()
    tracker.feed_score(_score(0.7))  # -> yellow
    assert tracker.state == YELLOW
    state = tracker.feed_score(_score(0.1))  # -> red
    assert state == RED


def test_passed_challenge_from_yellow_returns_green():
    tracker = EscalationTracker()
    tracker.feed_score(_score(0.7))  # -> yellow
    assert tracker.state == YELLOW
    state = tracker.challenge_response(passed=True)
    assert state == GREEN
    assert tracker.challenge_pending is False


def test_failed_challenge_from_yellow_goes_red():
    tracker = EscalationTracker()
    tracker.feed_score(_score(0.7))  # -> yellow
    state = tracker.challenge_response(passed=False)
    assert state == RED


def test_absent_challenge_response_treated_as_failed():
    tracker = EscalationTracker()
    tracker.feed_score(_score(0.7))  # -> yellow
    # "absent" response modeled as passed=False (caller times out -> False)
    state = tracker.challenge_response(passed=False)
    assert state == RED


def test_full_cycle_green_yellow_red_green():
    tracker = EscalationTracker()
    assert tracker.feed_score(_score(0.95)) == GREEN
    assert tracker.feed_score(_score(0.7)) == YELLOW
    assert tracker.feed_score(_score(0.1)) == RED
    # recovery requires a fresh high score after red
    assert tracker.feed_score(_score(0.95)) == GREEN


def test_thresholds_are_named_constants():
    assert isinstance(HIGH_THRESHOLD, float)
    assert isinstance(LOW_THRESHOLD, float)
    assert LOW_THRESHOLD < HIGH_THRESHOLD
