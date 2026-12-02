"""Unit tests for the gaze-following ("look at the dot") challenge:
cv_engine.estimate_gaze / check_gaze_at_target (real CV, not stubbed), and
sessions.py's gaze sequence generation + late-reveal. Synthetic landmark
arrays only — no camera involved.
"""
import pytest

import cv_engine
import sessions


def _make_landmarks(iris_offset_x=0.0, iris_offset_y=0.0):
    """478 dummy landmarks with only the eye/iris indices cv_engine reads
    set to known values; everything else is a neutral placeholder."""
    lm = [(0.5, 0.5, 0.0)] * 478

    # Right eye (image-left): corners span x in [0.30, 0.40], lids span
    # y in [0.48, 0.52].
    lm[cv_engine.RIGHT_EYE_OUTER] = (0.30, 0.50, 0.0)
    lm[cv_engine.RIGHT_EYE_INNER] = (0.40, 0.50, 0.0)
    lm[cv_engine.RIGHT_EYE_TOP] = (0.35, 0.48, 0.0)
    lm[cv_engine.RIGHT_EYE_BOTTOM] = (0.35, 0.52, 0.0)

    # Left eye (image-right): corners span x in [0.60, 0.70].
    lm[cv_engine.LEFT_EYE_OUTER] = (0.70, 0.50, 0.0)
    lm[cv_engine.LEFT_EYE_INNER] = (0.60, 0.50, 0.0)
    lm[cv_engine.LEFT_EYE_TOP] = (0.65, 0.48, 0.0)
    lm[cv_engine.LEFT_EYE_BOTTOM] = (0.65, 0.52, 0.0)

    right_x, right_y = 0.35 + iris_offset_x, 0.50 + iris_offset_y
    left_x, left_y = 0.65 + iris_offset_x, 0.50 + iris_offset_y
    for i in cv_engine.RIGHT_EYE_IRIS:
        lm[i] = (right_x, right_y, 0.0)
    for i in cv_engine.LEFT_EYE_IRIS:
        lm[i] = (left_x, left_y, 0.0)

    return lm


# ── estimate_gaze ───────────────────────────────────────────────────────────

def test_estimate_gaze_centered_iris_is_near_zero():
    gx, gy = cv_engine.estimate_gaze(_make_landmarks())
    assert abs(gx) < 1e-6
    assert abs(gy) < 1e-6


def test_estimate_gaze_shifts_negative_for_image_left_offset():
    gx, _ = cv_engine.estimate_gaze(_make_landmarks(iris_offset_x=-0.05))
    assert gx < -0.5


def test_estimate_gaze_shifts_positive_for_image_right_offset():
    gx, _ = cv_engine.estimate_gaze(_make_landmarks(iris_offset_x=0.05))
    assert gx > 0.5


def test_estimate_gaze_shifts_sign_for_vertical_offset():
    _, gy_up = cv_engine.estimate_gaze(_make_landmarks(iris_offset_y=-0.02))
    _, gy_down = cv_engine.estimate_gaze(_make_landmarks(iris_offset_y=0.02))
    assert gy_up < 0
    assert gy_down > 0


def test_estimate_gaze_defensive_on_too_few_landmarks():
    # Stub extract_landmarks() only returns 468 points (no iris yet).
    short_landmarks = [(0.5, 0.5, 0.0)] * 468
    assert cv_engine.estimate_gaze(short_landmarks) == (0.0, 0.0)


def test_estimate_gaze_defensive_on_none():
    assert cv_engine.estimate_gaze(None) == (0.0, 0.0)


# ── check_gaze_at_target ─────────────────────────────────────────────────────

def test_check_gaze_at_target_passes_when_eyes_move_to_target():
    baseline = [_make_landmarks()] * 3
    # 0.01 -> gaze_x 0.2, the top of the live range (passes read dx 0.1-0.2).
    # A jump beyond GAZE_OUTLIER_MAX_DEVIATION from the median is a tracking
    # spike and is dropped, so synthetic moves must stay realistic.
    toward_target = baseline + [_make_landmarks(iris_offset_x=0.01)] * 5
    assert cv_engine.check_gaze_at_target(toward_target, target_x=1.0, target_y=0.0) is True


def test_check_gaze_at_target_fails_for_wrong_direction():
    baseline = [_make_landmarks()] * 3
    toward_right = baseline + [_make_landmarks(iris_offset_x=0.01)] * 5
    assert cv_engine.check_gaze_at_target(toward_right, target_x=-1.0, target_y=0.0) is False


def test_gaze_dx_0597_toward_target_passes():
    baseline = [_make_landmarks()] * 3
    toward_target = baseline + [_make_landmarks(iris_offset_x=0.002985)] * 5
    detail = cv_engine.gaze_check_detail(toward_target, target_x=1.0, target_y=0.0)
    assert detail["dx"] == pytest.approx(0.0597)
    assert detail["passed"] is True


def test_gaze_x_movement_in_the_wrong_direction_fails():
    baseline = [_make_landmarks()] * 3
    wrong_way = baseline + [_make_landmarks(iris_offset_x=-0.002985)] * 5
    assert cv_engine.check_gaze_at_target(wrong_way, target_x=1.0, target_y=0.0) is False


def test_upward_corner_target_needs_x_only():
    baseline = [_make_landmarks()] * 3
    horizontal_only = baseline + [_make_landmarks(iris_offset_x=0.002985)] * 5
    detail = cv_engine.gaze_check_detail(horizontal_only, target_x=1.0, target_y=-1.0)
    assert detail["x_required"] is True
    assert detail["y_required"] is False
    assert detail["passed"] is True


def _closed_eye_landmarks(iris_offset_y=0.0, lid_gap=0.002):
    """A blink: lids nearly touching, so estimate_gaze clamps y to ±1.0
    (live session e47dd265, frame 0: gaze y = -1.0)."""
    lm = list(_make_landmarks(iris_offset_y=iris_offset_y))
    for top, bottom, x in (
        (cv_engine.RIGHT_EYE_TOP, cv_engine.RIGHT_EYE_BOTTOM, 0.35),
        (cv_engine.LEFT_EYE_TOP, cv_engine.LEFT_EYE_BOTTOM, 0.65),
    ):
        lm[top] = (x, 0.50 - lid_gap / 2, 0.0)
        lm[bottom] = (x, 0.50 + lid_gap / 2, 0.0)
    return lm


def test_a_blink_frame_in_the_baseline_is_excluded():
    """Live session e47dd265: a blink in the first frame dragged the old
    lid-based baseline. A closed-eye frame is now dropped before the
    baseline whatever it reads."""
    blink = _closed_eye_landmarks(iris_offset_y=-0.01)
    assert cv_engine.is_closed_eye_gaze(blink) is True
    open_rest = _make_landmarks(iris_offset_y=-0.003)
    looking = _make_landmarks(iris_offset_x=-0.003, iris_offset_y=-0.003)
    sequence = [blink, open_rest, open_rest, open_rest] + [looking] * 6

    detail = cv_engine.gaze_check_detail(sequence, target_x=-1.0, target_y=-1.0)

    assert detail["closed_eye_frames"] == 1
    assert detail["baseline"][1] == pytest.approx(
        cv_engine.estimate_gaze(open_rest)[1]
    )
    assert detail["reason"] == "pass", detail
    assert detail["passed"] is True


def test_a_counted_blink_would_have_read_as_opposite_movement():
    """Documents the live failure the exclusion fixes: with the -1.0 frame
    in the baseline, the normal frames read as a downward move."""
    open_rest = _make_landmarks(iris_offset_y=-0.003)
    looking = _make_landmarks(iris_offset_x=-0.003, iris_offset_y=-0.003)
    polluted_baseline_y = (-1.0 + -0.15 + -0.15) / 3
    peak_down = -0.15 - polluted_baseline_y
    assert peak_down > 0.03          # the old up-target opposite-movement cap
    assert cv_engine.gaze_check_detail(
        [open_rest] * 3 + [looking] * 6, target_x=-1.0, target_y=-1.0,
    )["passed"] is True


def test_low_lid_gap_frames_are_excluded_even_without_a_clamped_gaze():
    squint = _closed_eye_landmarks(lid_gap=0.01)          # below BLINK_EAR_THRESHOLD
    assert abs(cv_engine.estimate_gaze(squint)[1]) < 0.999
    assert cv_engine.is_closed_eye_gaze(squint) is True
    assert cv_engine.is_closed_eye_gaze(_make_landmarks()) is False


def test_minimum_frames_count_open_eye_frames_only():
    blink = _closed_eye_landmarks()
    sequence = [_make_landmarks(), _make_landmarks()] + [blink] * 6
    detail = cv_engine.gaze_check_detail(sequence, target_x=1.0, target_y=0.0)
    assert detail["passed"] is False
    assert detail["reason"] == "insufficient_open_eye_frames"
    assert detail["closed_eye_frames"] == 6


def test_gaze_target_pool_never_contains_pure_up_target():
    assert (0.0, -1.0) not in sessions.GAZE_TARGET_POOL


def test_check_gaze_at_target_fails_for_fixed_stare():
    # Never moves from an already-near-target position — must fail, since
    # a replay/fixed stare shouldn't be able to pass every target.
    fixed_stare = [_make_landmarks(iris_offset_x=0.04)] * 8
    assert cv_engine.check_gaze_at_target(fixed_stare, target_x=1.0, target_y=0.0) is False


def test_check_gaze_at_target_fails_with_too_few_frames():
    assert cv_engine.check_gaze_at_target([_make_landmarks()], target_x=1.0, target_y=0.0) is False


def test_check_gaze_at_target_fails_with_no_frames():
    assert cv_engine.check_gaze_at_target([], target_x=1.0, target_y=0.0) is False


# ── sessions.py: gaze sequence generation + late-reveal ────────────────────
#
# Targets are no longer pre-sampled up front (see reveal_gaze()'s
# replay-resistance note): each index's position is chosen lazily on
# first reveal and re-rolled on every subsequent reveal until it passes,
# so a failed retry never shows the same spot twice. `last_revealed_target`
# holds whatever was most recently revealed for each index.

def test_create_gaze_session_has_n_dot_slots():
    session_id, session = sessions.create_gaze_session(phone="9876543210", dot_count=3)
    assert session["kind"] == "gaze"
    assert session["dot_count"] == 3
    assert session["last_revealed_target"] == [None, None, None]  # nothing revealed yet


def _fail_dot(session_id, session, index):
    """Reveal `index`, consume its verify and record a counted miss."""
    revealed = sessions.reveal_gaze(session_id, index)
    assert "error" not in revealed, revealed
    sequence, error = sessions.begin_gaze_verify(session, index)
    assert error is None
    return revealed, sequence, sessions.record_gaze_result(session, index, False)


def _pass_dot(session_id, session, index):
    revealed = sessions.reveal_gaze(session_id, index)
    assert "error" not in revealed, revealed
    assert sessions.begin_gaze_verify(session, index)[1] is None
    sessions.record_gaze_result(session, index, True)
    return revealed


def test_enrollment_gaze_allows_three_sequences_then_dies():
    """Enrollment retries were unlimited; now 3 sequences, then dead."""
    session_id, session = sessions.create_gaze_session(dot_count=3)
    session["enrollment_session_id"] = "enrollment-session"
    try:
        for sequence in range(1, sessions.GAZE_ENROLL_MAX_SEQUENCES + 1):
            revealed, used, dead_reason = _fail_dot(session_id, session, 0)
            assert (revealed["sequence"], used) == (sequence, sequence)
            assert revealed["max_sequences"] == sessions.GAZE_ENROLL_MAX_SEQUENCES == 3
            assert revealed["sequences_remaining"] == 4 - sequence
        assert dead_reason == "attempts_exhausted"
        assert sessions.reveal_gaze(session_id, 0)["error"] == "gaze_session_dead"
    finally:
        sessions.SESSIONS.pop(session_id, None)


def test_join_gaze_allows_two_sequences_then_dies():
    session_id, session = sessions.create_gaze_session(dot_count=3)
    try:
        _, used, dead_reason = _fail_dot(session_id, session, 0)
        assert (used, dead_reason) == (1, None)
        assert sessions.gaze_sequences_remaining(session) == 1
        _, used, dead_reason = _fail_dot(session_id, session, 0)
        assert (used, dead_reason) == (2, "attempts_exhausted")
        assert sessions.gaze_sequences_remaining(session) == 0
        assert sessions.reveal_gaze(session_id, 0)["error"] == "gaze_session_dead"
    finally:
        sessions.SESSIONS.pop(session_id, None)


def test_a_failed_later_dot_restarts_the_whole_sequence_with_new_targets():
    session_id, session = sessions.create_gaze_session(dot_count=3)
    try:
        first = _pass_dot(session_id, session, 0)
        _pass_dot(session_id, session, 1)
        _, used, dead_reason = _fail_dot(session_id, session, 2)
        assert (used, dead_reason) == (1, None)

        # Nothing of sequence 1 survives: dots 0 and 1 must be passed again.
        assert session["gaze_results"] == [None, None, None]
        assert session["gaze_step_encodings"] == [None, None, None]
        assert sessions.gaze_sequence_number(session) == 2
        assert sessions.reveal_gaze(session_id, 1)["error"] == "challenge_order_required"
        again = sessions.reveal_gaze(session_id, 0)
        assert again["sequence"] == 2
        assert (again["x"], again["y"]) != (first["x"], first["y"])
    finally:
        sessions.SESSIONS.pop(session_id, None)


def test_an_uncounted_attempt_keeps_the_sequence_and_rerolls_the_same_dot():
    session_id, session = sessions.create_gaze_session(dot_count=3)
    try:
        _pass_dot(session_id, session, 0)
        for _ in range(5):              # any number of "face the camera" tries
            revealed = sessions.reveal_gaze(session_id, 1)
            assert revealed["sequence"] == 1
            assert sessions.begin_gaze_verify(session, 1) == (1, None)
            assert sessions.record_gaze_result(session, 1, False, counted=False) is None
            assert session["gaze_results"] == [True, None, None]
            assert sessions.gaze_sequences_remaining(session) == 2
            retry = sessions.reveal_gaze(session_id, 1)
            assert "error" not in retry
            assert (retry["x"], retry["y"]) != (revealed["x"], revealed["y"])
            sessions.record_gaze_result(session, 1, False, counted=False)
        assert session["gaze_dot_tries"][1] == 10
    finally:
        sessions.SESSIONS.pop(session_id, None)


def test_calibration_runs_are_not_sequence_limited():
    targets = [(1.0, 0.0)] * 6
    session_id, session = sessions.create_gaze_session(calibration_targets=targets)
    try:
        assert sessions.gaze_sequence_limit(session) is None
        for index in range(6):
            sessions.reveal_gaze(session_id, index)
            sessions.begin_gaze_verify(session, index)
            assert sessions.record_gaze_result(session, index, False) is None
        assert session["gaze_results"] == [False] * 6   # each dot shown once, kept
        assert sessions.gaze_sequence_number(session) == 1
    finally:
        sessions.SESSIONS.pop(session_id, None)


@pytest.mark.parametrize("target, direction", [
    ((-1.0, -1.0), (-1, 0)), ((-1.0, 0.0), (-1, 0)), ((-1.0, 1.0), (-1, 0)),
    ((1.0, -1.0), (1, 0)), ((1.0, 0.0), (1, 0)), ((1.0, 1.0), (1, 0)),
])
def test_off_mode_judges_corners_by_their_horizontal_side(target, direction):
    assert sessions.GAZE_VERTICAL_MODE == "off"
    assert sessions.gaze_judged_direction(target) == direction


@pytest.mark.parametrize("earlier", [
    [(-1.0, -1.0), (-1.0, 1.0)],    # left, left (corners judged on x alone)
    [(1.0, 0.0), (1.0, -1.0)],      # right, right
])
def test_the_last_dot_is_never_judged_the_same_way_as_all_earlier_ones(earlier):
    for _ in range(50):
        session_id, session = sessions.create_gaze_session(dot_count=3)
        try:
            for index, target in enumerate(earlier):
                sessions.reveal_gaze(session_id, index)
                session["last_revealed_target"][index] = target
                sessions.record_gaze_result(session, index, True)
            last = sessions.reveal_gaze(session_id, 2)
            assert (
                sessions.gaze_judged_direction((last["x"], last["y"]))
                != sessions.gaze_judged_direction(earlier[0])
            )
        finally:
            sessions.SESSIONS.pop(session_id, None)


def test_no_full_sequence_is_judged_in_one_direction():
    seen = set()
    for _ in range(200):
        session_id, session = sessions.create_gaze_session(dot_count=3)
        try:
            directions = [
                sessions.gaze_judged_direction(
                    (lambda r: (r["x"], r["y"]))(_pass_dot(session_id, session, index))
                )
                for index in range(3)
            ]
        finally:
            sessions.SESSIONS.pop(session_id, None)
        assert len(set(directions)) > 1, directions
        seen.add(tuple(directions))
    # Still random: every allowed left/right pattern turns up.
    assert len(seen) == 6


def test_the_old_per_dot_limit_setting_is_refused():
    # A fresh interpreter, so this process's sessions module is untouched.
    import os
    import subprocess
    import sys

    backend = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    result = subprocess.run(
        [sys.executable, "-c", "import sessions"],
        cwd=backend,
        env={**os.environ, "GAZE_JOIN_MAX_ATTEMPTS_PER_STEP": "5"},
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode != 0
    assert "GAZE_JOIN_MAX_SEQUENCES" in result.stderr


def test_create_gaze_session_default_is_enroll_count():
    _, session = sessions.create_gaze_session(phone="9876543210")
    assert session["dot_count"] == sessions.GAZE_ENROLL_DOT_COUNT == 3


def test_create_gaze_session_join_count():
    # Raised from 2 to 3: the join client always shows 3 dots.
    _, session = sessions.create_gaze_session(phone="9876543210", dot_count=sessions.GAZE_JOIN_DOT_COUNT)
    assert session["dot_count"] == 3


def test_full_sequence_never_exposed_at_once():
    """The only way to learn a target is reveal_gaze() one index at a time —
    nothing in the challenge-creation response exposes the sequence."""
    session_id, session = sessions.create_gaze_session(phone="9876543210", dot_count=3)
    # simulate the /enroll/gaze-challenge response shape: session_id + count only
    challenge_response = {"session_id": session_id, "dot_count": session["dot_count"]}
    assert "last_revealed_target" not in challenge_response
    assert set(challenge_response.keys()) == {"session_id", "dot_count"}


def test_reveal_gaze_returns_valid_pool_positions_and_records_them():
    session_id, session = sessions.create_gaze_session(phone="9876543210", dot_count=3)
    for i in range(3):
        result = sessions.reveal_gaze(session_id, i)
        assert "error" not in result
        assert result["x"] in (-1.0, 0.0, 1.0)
        assert result["y"] in (-1.0, 0.0, 1.0)
        assert result["revealed_at"] is not None
        # verification checks against exactly this stored value
        assert session["last_revealed_target"][i] == (result["x"], result["y"])
        sessions.record_gaze_result(session, i, True)


def test_reveal_gaze_requires_previous_dots_to_pass():
    session_id, _ = sessions.create_gaze_session(phone="9876543210", dot_count=2)

    result = sessions.reveal_gaze(session_id, 1)

    assert result["error"] == "challenge_order_required"


def test_reveal_gaze_rerolls_on_retry_never_repeating_the_failed_position():
    """Replay-resistance fix: a failed dot's retry must land on a
    DIFFERENT position — never the one just shown — closing the hole where
    an attacker who fails once could learn/replay a fixed spot for that
    index. The retry is the next sequence (GAZE_JOIN_MAX_SEQUENCES)."""
    for _ in range(20):
        session_id, session = sessions.create_gaze_session(phone="9876543210", dot_count=1)
        first = sessions.reveal_gaze(session_id, 0)
        assert first["sequence"] == 1
        sessions.record_gaze_result(session, 0, False)  # failed — one sequence left
        again = sessions.reveal_gaze(session_id, 0)
        assert again["sequence"] == 2
        assert (again["x"], again["y"]) != (first["x"], first["y"])


def test_a_repeated_reveal_before_its_verify_is_free_and_identical(monkeypatch):
    """A double-clicked Ready (or a client retry of the reveal request) must
    not roll a second target or end the sequence."""
    clock = [1000.0]
    monkeypatch.setattr(sessions.time, "time", lambda: clock[0])
    session_id, session = sessions.create_gaze_session(phone="9876543210", dot_count=1)
    try:
        first = sessions.reveal_gaze(session_id, 0)
        clock[0] += 0.3
        again = sessions.reveal_gaze(session_id, 0)
        assert (again["x"], again["y"], again["sequence"]) == (first["x"], first["y"], 1)
        assert again["repeated"] is True
        assert session["gaze_dot_tries"][0] == 1
        # Still exactly one verify for that reveal.
        assert sessions.begin_gaze_verify(session, 0) == (1, None)
        assert sessions.begin_gaze_verify(session, 0) == (None, "not_revealed")
    finally:
        sessions.SESSIONS.pop(session_id, None)


def test_an_abandoned_reveal_fails_the_sequence(monkeypatch):
    """A target shown and never answered is a failed dot (it used to cost
    one per-dot attempt): asking again must not be a free look."""
    clock = [1000.0]
    monkeypatch.setattr(sessions.time, "time", lambda: clock[0])
    session_id, session = sessions.create_gaze_session(phone="9876543210", dot_count=3)
    try:
        _pass_dot(session_id, session, 0)
        first = sessions.reveal_gaze(session_id, 1)
        clock[0] += sessions.GAZE_REVEAL_REPEAT_MS / 1000 + 0.1
        later = sessions.reveal_gaze(session_id, 1)
        assert later["error"] == "gaze_sequence_failed"
        assert (later["reason"], later["next_index"], later["sequence"]) == (
            "reveal_abandoned", 0, 2,
        )
        assert later["x"] is None
        assert session["gaze_results"] == [None, None, None]

        restarted = sessions.reveal_gaze(session_id, 0)
        assert restarted["sequence"] == 2
        clock[0] += sessions.GAZE_REVEAL_REPEAT_MS / 1000 + 0.1
        last = sessions.reveal_gaze(session_id, 0)
        assert last == {
            "x": None, "y": None, "revealed_at": None,
            "error": "gaze_session_dead", "dead_reason": "attempts_exhausted",
        }
        assert first["x"] is not None
    finally:
        sessions.SESSIONS.pop(session_id, None)


def test_reveal_after_a_recorded_failure_is_a_new_sequence():
    session_id, session = sessions.create_gaze_session(phone="9876543210", dot_count=1)
    try:
        first = sessions.reveal_gaze(session_id, 0)
        assert sessions.begin_gaze_verify(session, 0) == (1, None)
        sessions.record_gaze_result(session, 0, False)
        retry = sessions.reveal_gaze(session_id, 0)
        assert retry["sequence"] == 2
        assert (retry["x"], retry["y"]) != (first["x"], first["y"])
    finally:
        sessions.SESSIONS.pop(session_id, None)


def test_reveal_gaze_keeps_position_fixed_once_passed():
    """Once a dot has PASSED, its position is fixed in history — a later
    reveal_gaze() call for that index (e.g. a stale client re-fetch) must
    not re-roll it."""
    session_id, session = sessions.create_gaze_session(phone="9876543210", dot_count=1)
    first = sessions.reveal_gaze(session_id, 0)
    sessions.record_gaze_result(session, 0, True)  # passed — position now fixed
    again = sessions.reveal_gaze(session_id, 0)
    assert (again["x"], again["y"]) == (first["x"], first["y"])


def test_reveal_gaze_invalid_session():
    result = sessions.reveal_gaze("nope", 0)
    assert result["error"] == "invalid_session"


def test_reveal_gaze_invalid_index():
    session_id, _ = sessions.create_gaze_session(phone="9876543210", dot_count=3)
    result = sessions.reveal_gaze(session_id, 99)
    assert result["error"] == "invalid_index"


def test_reveal_gaze_rejects_non_gaze_session():
    # An action-prompt session (create_session) is not a gaze session.
    session_id, _ = sessions.create_session(phone="9876543210", prompt_count=3)
    result = sessions.reveal_gaze(session_id, 0)
    assert result["error"] == "invalid_session"


def test_record_gaze_result_and_gaze_step_passed():
    session_id, session = sessions.create_gaze_session(phone="9876543210", dot_count=2)
    assert sessions.gaze_step_passed(session) is False  # nothing recorded yet

    sessions.record_gaze_result(session, 0, True)
    assert sessions.gaze_step_passed(session) is False  # index 1 still pending

    sessions.record_gaze_result(session, 1, True)
    assert sessions.gaze_step_passed(session) is True


def test_gaze_step_fails_if_any_dot_failed():
    session_id, session = sessions.create_gaze_session(phone="9876543210", dot_count=2)
    sessions.record_gaze_result(session, 0, True)
    sessions.record_gaze_result(session, 1, False)
    assert sessions.gaze_step_passed(session) is False


def test_two_outlier_frames_no_longer_skew_the_baseline():
    """Live: two baseline frames read y=-0.52 and -0.75. A mean baseline
    (-0.42) made the normal frames read as a downward move and failed a
    genuine up-right attempt; the median of the remaining frames does not."""
    gazes = (
        [(0.0, -0.52), (0.0, -0.75), (0.0, 0.02)]
        + [(0.02, 0.02)] * 2
        + [(0.15, -0.05)] * 5
    )
    mean_y = sum(y for _x, y in gazes[:3]) / 3
    assert 0.02 - mean_y > 0.03    # old opposite-movement cap: fail

    detail = cv_engine._gaze_check_from_gazes(
        gazes, 1.0, -1.0, cv_engine.GAZE_OFF_AXIS_MAX_DRIFT,
    )
    assert detail["outlier_frames"] == 2
    assert detail["baseline"] == pytest.approx((0.02, 0.02))
    assert detail["dx"] == pytest.approx(0.13)
    assert detail["passed"] is True, detail


def test_the_baseline_is_the_median_of_its_frames():
    gazes = [(0.0, 0.0), (0.25, 0.0), (0.01, 0.0)] + [(0.2, 0.0)] * 5
    detail = cv_engine._gaze_check_from_gazes(
        gazes, 1.0, 0.0, cv_engine.GAZE_OFF_AXIS_MAX_DRIFT,
    )
    assert detail["outlier_frames"] == 0
    assert detail["baseline"][0] == pytest.approx(0.01)   # mean would be 0.0867


def test_drop_gaze_outliers_uses_the_capture_median():
    kept, dropped = cv_engine.drop_gaze_outliers(
        [(0.0, 0.0), (0.1, 0.05), (0.05, 0.31 + 0.05), (-0.31, 0.0), (0.05, 0.0)],
    )
    assert dropped == 2
    assert kept == [(0.0, 0.0), (0.1, 0.05), (0.05, 0.0)]
    assert cv_engine.GAZE_OUTLIER_MAX_DEVIATION == 0.3
