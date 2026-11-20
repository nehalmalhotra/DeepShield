"""Unit tests for EscalationTracker — pure state machine, no camera/network.

Every transition is smoothed: TRIGGER_COUNT of the last WINDOW_SIZE face
frames must agree, and no-face is judged by elapsed time, not frame count.
"""
import pytest

import escalation
from escalation import (
    GREEN, HIGH_THRESHOLD, LOW_THRESHOLD, NO_FACE_YELLOW_SECONDS, RED,
    TRIGGER_COUNT, WINDOW_SIZE, YELLOW, EscalationTracker,
)

MID = (HIGH_THRESHOLD + LOW_THRESHOLD) / 2
LOW = LOW_THRESHOLD - 0.1


def _score(value):
    return {"score": value, "signals": {"reason": "match"}}


def _reason(reason):
    return {"score": None, "signals": {"reason": reason}}


def _feed(tracker, result, times, start=0.0, step=0.5):
    """Feed `result` `times` times at a fixed frame interval. Returns the
    list of states and the timestamp after the last frame."""
    states, now = [], start
    for _ in range(times):
        states.append(tracker.feed_score(result, now=now))
        now += step
    return states, now


def test_starts_green():
    tracker = EscalationTracker()
    assert tracker.state == GREEN


def test_high_score_stays_green():
    tracker = EscalationTracker()
    states, _ = _feed(tracker, _score(HIGH_THRESHOLD), WINDOW_SIZE * 2)
    assert set(states) == {GREEN}


# ── Smoothing ────────────────────────────────────────────────────────────────

def test_one_bad_frame_changes_nothing():
    tracker = EscalationTracker()
    _feed(tracker, _score(0.95), WINDOW_SIZE)
    assert tracker.feed_score(_score(0.0), now=10) == GREEN
    assert tracker.feed_score(_score(0.95), now=11) == GREEN
    assert tracker.challenge_pending is False


def test_one_doubtful_frame_changes_nothing():
    tracker = EscalationTracker()
    assert tracker.feed_score(_score(MID), now=0) == GREEN
    assert tracker.challenge_pending is False


def test_bad_frames_below_trigger_count_in_the_window_stay_green():
    tracker = EscalationTracker()
    # One bad frame in three: no window of 5 ever holds more than 2 bad.
    pattern = [0.95, 0.0, 0.95, 0.95, 0.0, 0.95, 0.95, 0.0]
    for i, value in enumerate(pattern):
        assert tracker.feed_score(_score(value), now=i) == GREEN


def test_mid_score_goes_yellow_and_flags_challenge():
    tracker = EscalationTracker()
    states, _ = _feed(tracker, _score(MID), TRIGGER_COUNT)
    assert states == [GREEN] * (TRIGGER_COUNT - 1) + [YELLOW]
    assert tracker.challenge_pending is True


def test_low_score_goes_red_after_trigger_count_frames():
    tracker = EscalationTracker()
    states, _ = _feed(tracker, _score(LOW), TRIGGER_COUNT)
    # Straight to red without stopping at yellow: these are definite
    # mismatches, not doubt.
    assert states == [GREEN] * (TRIGGER_COUNT - 1) + [RED]
    assert tracker.challenge_pending is False


def test_trigger_counts_frames_within_the_window_not_consecutively():
    tracker = EscalationTracker()
    for i, value in enumerate([LOW, 0.95, LOW, 0.95]):
        assert tracker.feed_score(_score(value), now=i) == GREEN
    # Third bad frame inside the last WINDOW_SIZE -> red.
    assert tracker.feed_score(_score(LOW), now=5) == RED


def test_old_bad_frames_slide_out_of_the_window():
    tracker = EscalationTracker()
    _feed(tracker, _score(LOW), TRIGGER_COUNT - 1)
    _feed(tracker, _score(0.95), WINDOW_SIZE, start=10)
    # The early bad frames are gone; two more bad ones are not enough.
    states, _ = _feed(tracker, _score(LOW), TRIGGER_COUNT - 1, start=20)
    assert set(states) == {GREEN}


def test_low_score_from_yellow_goes_red():
    tracker = EscalationTracker()
    _feed(tracker, _score(MID), TRIGGER_COUNT)
    assert tracker.state == YELLOW
    states, _ = _feed(tracker, _score(0.1), TRIGGER_COUNT, start=10)
    assert states[-1] == RED


def test_yellow_does_not_decay_to_green_on_good_scores():
    """Yellow is resolved by its challenge, so a challenge is never left
    outstanding while the badge shows green."""
    tracker = EscalationTracker()
    _feed(tracker, _score(MID), TRIGGER_COUNT)
    states, _ = _feed(tracker, _score(0.99), WINDOW_SIZE * 2, start=10)
    assert set(states) == {YELLOW}
    assert tracker.challenge_pending is True


# ── No face ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("reason", [escalation.REASON_NO_FACE, escalation.REASON_BAD_FRAME])
def test_no_face_goes_yellow_after_the_grace_period_never_red(reason):
    tracker = EscalationTracker()
    assert tracker.feed_score(_reason(reason), now=100.0) == GREEN
    assert tracker.feed_score(_reason(reason), now=100.0 + NO_FACE_YELLOW_SECONDS - 0.01) == GREEN
    assert tracker.feed_score(_reason(reason), now=100.0 + NO_FACE_YELLOW_SECONDS) == YELLOW
    assert tracker.challenge_pending is True
    # Any amount more of no-face stays yellow: the challenge decides.
    states, _ = _feed(tracker, _reason(reason), 200, start=110.0)
    assert set(states) == {YELLOW}


def test_no_face_frames_do_not_enter_the_window():
    tracker = EscalationTracker()
    _feed(tracker, _score(0.95), WINDOW_SIZE)
    tracker.feed_score(_reason("no_face"), now=10)
    assert tracker.window() == [escalation.GOOD] * WINDOW_SIZE


def test_a_face_resets_the_no_face_timer():
    tracker = EscalationTracker()
    tracker.feed_score(_reason("no_face"), now=0.0)
    tracker.feed_score(_reason("no_face"), now=NO_FACE_YELLOW_SECONDS - 0.5)
    tracker.feed_score(_score(0.95), now=NO_FACE_YELLOW_SECONDS - 0.4)
    # The timer restarts here, so 2.9 s more of no-face is still green.
    assert tracker.feed_score(_reason("no_face"), now=NO_FACE_YELLOW_SECONDS) == GREEN
    assert tracker.feed_score(
        _reason("no_face"), now=2 * NO_FACE_YELLOW_SECONDS - 0.1) == GREEN


def test_no_face_uses_the_injected_clock_by_default():
    clock = {"t": 50.0}
    tracker = EscalationTracker(clock=lambda: clock["t"])
    tracker.feed_score(_reason("no_face"))
    clock["t"] += NO_FACE_YELLOW_SECONDS
    assert tracker.feed_score(_reason("no_face")) == YELLOW


# ── Other reasons ────────────────────────────────────────────────────────────

def test_multiple_faces_count_as_doubt():
    tracker = EscalationTracker()
    states, _ = _feed(tracker, _reason(escalation.REASON_MULTIPLE_FACES), TRIGGER_COUNT)
    assert states[-1] == YELLOW


def test_no_baseline_fails_closed():
    tracker = EscalationTracker()
    states, _ = _feed(tracker, _reason(escalation.REASON_NO_BASELINE), TRIGGER_COUNT)
    assert states[-1] == RED


def test_a_result_with_no_signals_at_all_is_absent():
    tracker = EscalationTracker()
    assert tracker.feed_score({"score": None, "signals": None}, now=0) == GREEN
    assert tracker.window() == []


# ── Challenges ───────────────────────────────────────────────────────────────

def test_passed_challenge_from_yellow_returns_green_with_a_fresh_window():
    tracker = EscalationTracker()
    _feed(tracker, _score(MID), TRIGGER_COUNT)
    assert tracker.state == YELLOW
    assert tracker.challenge_response(passed=True) == GREEN
    assert tracker.challenge_pending is False
    assert tracker.window() == []
    # The doubtful frames that caused yellow do not re-trigger it at once.
    assert tracker.feed_score(_score(MID), now=50) == GREEN


def test_failed_challenge_from_yellow_goes_red():
    tracker = EscalationTracker()
    _feed(tracker, _score(MID), TRIGGER_COUNT)
    assert tracker.challenge_response(passed=False) == RED


def test_absent_challenge_response_treated_as_failed():
    tracker = EscalationTracker()
    _feed(tracker, _score(MID), TRIGGER_COUNT)
    # "absent" response modeled as passed=False (caller times out -> False)
    assert tracker.challenge_response(passed=False) == RED


def test_challenge_response_outside_yellow_is_a_no_op():
    tracker = EscalationTracker()
    assert tracker.challenge_response(passed=False) == GREEN
    assert tracker.challenge_response(passed=True) == GREEN


def test_red_is_terminal():
    tracker = EscalationTracker()
    _feed(tracker, _score(LOW), TRIGGER_COUNT)
    assert tracker.state == RED
    states, _ = _feed(tracker, _score(0.99), WINDOW_SIZE * 2, start=10)
    assert set(states) == {RED}
    assert tracker.challenge_response(passed=True) == RED


def test_full_cycle_green_yellow_green_red():
    tracker = EscalationTracker()
    assert _feed(tracker, _score(0.95), 2)[0][-1] == GREEN
    assert _feed(tracker, _score(0.7), TRIGGER_COUNT, start=5)[0][-1] == YELLOW
    assert tracker.challenge_response(passed=True) == GREEN
    assert _feed(tracker, _score(0.1), TRIGGER_COUNT, start=10)[0][-1] == RED


# ── Constants ────────────────────────────────────────────────────────────────

def test_thresholds_are_named_constants():
    assert isinstance(HIGH_THRESHOLD, float)
    assert isinstance(LOW_THRESHOLD, float)
    assert LOW_THRESHOLD < HIGH_THRESHOLD
    assert escalation.MATCH_DISTANCE < escalation.MISMATCH_DISTANCE
    assert 1 <= TRIGGER_COUNT <= WINDOW_SIZE
    assert NO_FACE_YELLOW_SECONDS > 0
    assert 1 <= escalation.JOIN_MIN_MATCHING_FRAMES <= escalation.JOIN_MAX_FRAMES


# ── Repeated yellow episodes ─────────────────────────────────────────────────

def _yellow_episode(tracker, start):
    """Drive green -> yellow with doubtful frames, then pass the challenge.
    Returns the state reached on entry (yellow, or red if capped)."""
    states, _ = _feed(tracker, _score(MID), TRIGGER_COUNT, start=start, step=0.1)
    state = states[-1]
    if state == YELLOW:
        tracker.challenge_response(passed=True)
    return state


def test_a_third_yellow_episode_within_the_window_goes_red():
    """The look-alike loop: doubtful -> challenge passed -> green, again."""
    tracker = EscalationTracker()
    assert escalation.MAX_YELLOW_EPISODES == 2
    assert _yellow_episode(tracker, start=0) == YELLOW
    assert _yellow_episode(tracker, start=60) == YELLOW
    assert _yellow_episode(tracker, start=120) == RED
    assert tracker.challenge_pending is False


def test_yellow_episodes_older_than_the_window_do_not_count():
    tracker = EscalationTracker()
    window = escalation.YELLOW_EPISODE_WINDOW_SECONDS
    assert _yellow_episode(tracker, start=0) == YELLOW
    assert _yellow_episode(tracker, start=10) == YELLOW
    # The first two have aged out by the third.
    assert _yellow_episode(tracker, start=window + 20) == YELLOW
    assert len(tracker.yellow_episodes(now=window + 21)) == 1


def test_no_face_episodes_count_towards_the_cap():
    tracker = EscalationTracker()
    for start in (0.0, 30.0):
        tracker.feed_score(_reason("no_face"), now=start)
        assert tracker.feed_score(_reason("no_face"), now=start + NO_FACE_YELLOW_SECONDS) == YELLOW
        tracker.challenge_response(passed=True)
    tracker.feed_score(_reason("no_face"), now=60.0)
    assert tracker.feed_score(_reason("no_face"), now=60.0 + NO_FACE_YELLOW_SECONDS) == RED
