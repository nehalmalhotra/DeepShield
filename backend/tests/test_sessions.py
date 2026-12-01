"""Unit tests for sessions.py — expiry, late reveal, continuity/identity flags."""
import time

import sessions


def _fresh_session(prompt_count=3):
    session_id, session = sessions.create_session(phone="9876543210", prompt_count=prompt_count)
    return session_id, session


def test_create_and_get_session_roundtrip():
    session_id, session = _fresh_session()
    fetched = sessions.get_session(session_id)
    assert fetched is session
    assert fetched["phone"] == "9876543210"
    assert len(fetched["prompts"]) == 3


def test_unknown_session_returns_none():
    assert sessions.get_session("does-not-exist") is None


def test_expired_session_rejected():
    session_id, session = _fresh_session()
    session["created"] = time.time() - (sessions.SESSION_TIMEOUT_SECONDS + 1)
    assert sessions.get_session(session_id) is None


def test_create_session_evicts_expired_sessions(monkeypatch):
    now = 1000.0
    monkeypatch.setattr(sessions.time, "time", lambda: now)
    expired_id, _ = _fresh_session()

    monkeypatch.setattr(
        sessions.time,
        "time",
        lambda: now + sessions.SESSION_TIMEOUT_SECONDS + 1,
    )
    fresh_id, _ = _fresh_session()

    assert expired_id not in sessions.SESSIONS
    assert fresh_id in sessions.SESSIONS


def test_reveal_invalid_session():
    result = sessions.reveal("nope", 0)
    assert result["error"] == "invalid_session"


def test_reveal_invalid_index():
    session_id, _ = _fresh_session()
    result = sessions.reveal(session_id, 999)
    assert result["error"] == "invalid_index"


def test_reveal_resolves_direction_server_side():
    session_id, session = _fresh_session()
    # a directional prompt, already in its resolved PROMPTS-catalogue form
    session["prompts"][0] = "blink_turn_left"
    result = sessions.reveal(session_id, 0)
    assert result["param"] in ("left", "right")
    # the session's stored prompt is re-resolved to match the revealed param
    # (which may differ from the placeholder direction it started with)
    assert session["prompts"][0] == f"blink_turn_{result['param']}"


def test_reveal_nondirectional_prompt_has_null_param():
    session_id, session = _fresh_session()
    session["prompts"][0] = "smile_hold_2sec"
    result = sessions.reveal(session_id, 0)
    assert result["param"] is None
    assert result["revealed_at"] is not None


def _revealed_session(prompt="blink_smile", now_ms=0):
    """A one-step session whose step is revealed (an attempt in progress)."""
    session_id, session = _fresh_session(prompt_count=1)
    session["prompts"][0] = prompt
    sessions.reveal(session_id, 0, now_ms=now_ms)
    return session_id, session


def _assert_step_failed_not_session(session, reason_prefix):
    assert (sessions.step_continuity_failure(session, 0) or "").startswith(reason_prefix)
    assert session["continuity_broken"] is False
    assert session["dead_reason"] is None


def test_a_large_gap_fails_the_step_in_progress_not_the_session():
    _, session = _revealed_session()
    timestamps = [0, 1000, 6000]  # gap of 5000ms > 4000ms threshold
    sessions.check_monitor_continuity(session, timestamps, [True, True, True])
    _assert_step_failed_not_session(session, "monitor_gap")
    assert session["continuity_gap_ms"] == 5000


def test_a_large_gap_between_monitor_heartbeats_fails_the_step():
    _, session = _revealed_session()
    sessions.check_monitor_continuity(session, [0], [True])
    sessions.check_monitor_continuity(session, [4001], [True])

    _assert_step_failed_not_session(session, "monitor_gap")


def test_a_break_between_steps_fails_no_step_but_counts_the_time():
    _, session = _fresh_session(prompt_count=1)
    sessions.check_monitor_continuity(session, [0, 5000], [True, True])
    assert sessions.step_continuity_failure(session, 0) is None
    assert session["continuity_gap_ms"] == 5000
    assert session["dead_reason"] is None


def test_occlusion_is_in_the_enrollment_pool_and_can_be_a_retry():
    assert "occlusion" in sessions.ENROLLMENT_PROMPTS
    assert "occlusion" not in sessions.PROMPTS  # enrollment only, never in-call
    _, session = _fresh_session(prompt_count=1)
    session["prompts"][0] = "blink_smile"
    drawn = {sessions._retry_action(session, 0, "blink_smile") for _ in range(400)}
    assert "occlusion" in drawn
    assert "blink_smile" not in drawn


def test_a_reveal_alone_does_not_excuse_a_heartbeat_gap():
    # Only an in-flight submission excuses a gap, not the countdown/reveal.
    _, session = _fresh_session(prompt_count=1)
    session["last_monitor_ts"] = 0
    session["prompts"][0] = "blink_smile"

    assert sessions.reveal(session["session_id"], 0, now_ms=5000)["attempt"] == 1
    sessions.check_monitor_continuity(
        session, [sessions.CONTINUITY_GAP_MS + 1000], [True],
    )

    _assert_step_failed_not_session(session, "monitor_gap")


def test_in_flight_step_submission_is_exempt_from_heartbeat_gap():
    _, session = _fresh_session(prompt_count=1)
    session["last_monitor_ts"] = 0
    session["prompts"][0] = "blink_smile"
    sessions.reveal(session["session_id"], 0, now_ms=0)
    timing, error = sessions.begin_action_verify(
        session, 0, 1, received_ms=1000,
    )
    assert error is None
    assert timing["attempt"] == 1

    sessions.check_monitor_continuity(session, [5000], [True])
    assert session["continuity_broken"] is False

    sessions.finish_action_attempt(session, 0, False)
    assert session["action_verify_started_ms"] is None
    assert session["action_verify_gap_cap_ms"] is None


def test_in_flight_submission_excuses_at_most_window_plus_grace():
    _, session = _fresh_session(prompt_count=1)
    session["last_monitor_ts"] = 0
    session["prompts"][0] = "blink_smile"
    sessions.reveal(session["session_id"], 0, now_ms=0)
    sessions.begin_action_verify(session, 0, 1, received_ms=500)
    cap = session["action_verify_gap_cap_ms"]
    assert cap == min(
        sessions.ACTION_RESPONSE_WINDOW_MS + sessions.ACTION_NETWORK_GRACE_MS,
        sessions.ACTION_SUBMISSION_GAP_CAP_MS,
    )

    # The camera never comes back: past the cap the gap counts again, and
    # the timed-out submission no longer excuses anything.
    sessions.check_monitor_continuity(
        session, [500 + cap + sessions.CONTINUITY_GAP_MS + 100], [True],
    )
    # The submission timed out; the step it belonged to lost continuity.
    assert session["action_verify_started_ms"] is None
    assert session["continuity_gap_ms"] > sessions.CONTINUITY_GAP_MS


def test_in_flight_gap_cap_never_exceeds_ten_seconds():
    _, session = _fresh_session(prompt_count=1)
    session["prompts"][0] = "continuous_blink_5sec"
    sessions.reveal(session["session_id"], 0, now_ms=0)
    session["action_window_ms"][0] = 60000  # a very long action window
    sessions.begin_action_verify(session, 0, 1, received_ms=100)
    assert session["action_verify_gap_cap_ms"] == 10000


def test_occlusion_exempts_missing_faces_only_during_its_response_window():
    _, session = _fresh_session(prompt_count=1)
    session["prompts"][0] = "occlusion"
    sessions.reveal(session["session_id"], 0, now_ms=1000)

    window_end = 1000 + sessions.action_response_window_ms("occlusion")
    sessions.check_monitor_continuity(
        session, [1000, 2000, window_end], [False, False, False],
    )
    assert session["continuity_broken"] is False
    assert session["monitor_consecutive_no_face"] == 0

    after = [window_end + 100 * (n + 1) for n in range(sessions.CONTINUITY_MAX_CONSECUTIVE_NO_FACE)]
    sessions.check_monitor_continuity(session, after, [False] * len(after))
    _assert_step_failed_not_session(session, "consecutive_no_face")


def test_the_no_face_streak_is_five_heartbeats():
    assert sessions.CONTINUITY_MAX_CONSECUTIVE_NO_FACE == 5


def test_consecutive_no_face_fails_the_step_in_progress():
    _, session = _revealed_session()
    timestamps = [0, 100, 200, 300, 400, 500]
    present = [True, False, False, False, False, False]
    sessions.check_monitor_continuity(session, timestamps, present)
    _assert_step_failed_not_session(session, "consecutive_no_face count=5")
    # The streak starts over, so the retried step gets a clean count.
    assert session["monitor_consecutive_no_face"] == 0


def test_four_faceless_heartbeats_are_not_a_break():
    _, session = _revealed_session()
    sessions.check_monitor_continuity(session, [0, 1000, 2000, 3000, 4000], [True] + [False] * 4)
    assert sessions.step_continuity_failure(session, 0) is None
    assert session["monitor_consecutive_no_face"] == 4


def test_continuity_tracks_no_face_streak_across_batches():
    _, session = _revealed_session()
    for ts in (0, 1000, 2000, 3000):
        sessions.check_monitor_continuity(session, [ts], [False])
    assert sessions.step_continuity_failure(session, 0) is None

    sessions.check_monitor_continuity(session, [4000], [False])
    _assert_step_failed_not_session(session, "consecutive_no_face")


def test_continuity_resets_no_face_streak_after_face_returns():
    _, session = _fresh_session()
    sessions.check_monitor_continuity(session, [0], [False])
    sessions.check_monitor_continuity(session, [1000], [False])
    sessions.check_monitor_continuity(session, [2000], [True])
    sessions.check_monitor_continuity(session, [3000], [False])

    assert session["continuity_broken"] is False
    assert session["monitor_consecutive_no_face"] == 1


def test_continuity_ok_for_clean_stream():
    _, session = _fresh_session()
    timestamps = [0, 500, 1000, 1500]
    present = [True, True, True, True]
    sessions.check_monitor_continuity(session, timestamps, present)
    assert session["continuity_broken"] is False


def test_identity_consistency_flags_large_distance():
    _, session = _fresh_session()
    session["monitor_encodings"] = [[0.0] * 128, [1.0] * 128]  # L2 dist = 11.3+
    sessions.check_identity_consistency(session)
    assert session["identity_inconsistent"] is True


def test_identity_consistency_ok_for_matching_encodings():
    _, session = _fresh_session()
    session["monitor_encodings"] = [[0.1] * 128, [0.1] * 128]
    sessions.check_identity_consistency(session)
    assert session["identity_inconsistent"] is False


def test_identity_consistency_needs_at_least_two_encodings():
    _, session = _fresh_session()
    session["monitor_encodings"] = [[0.1] * 128]
    sessions.check_identity_consistency(session)
    assert session["identity_inconsistent"] is False


def test_l2_distance():
    assert sessions.l2_distance([0, 0], [3, 4]) == 5.0


def test_only_cumulative_lost_time_over_the_limit_ends_the_session():
    _, session = _fresh_session(prompt_count=1)
    session["prompts"][0] = "blink_smile"
    limit_ms = sessions.ENROLLMENT_CONTINUITY_MAX_GAP_SECONDS * 1000
    assert limit_ms == 15000
    # Faceless heartbeats one second apart: 15 s of them is still allowed.
    sessions.check_monitor_continuity(session, [0], [False])
    for ts in range(1000, 16000, 1000):
        sessions.check_monitor_continuity(session, [ts], [False])
    assert session["continuity_no_face_ms"] == 15000
    assert session["dead_reason"] is None

    sessions.check_monitor_continuity(session, [16000], [False])
    assert session["continuity_broken"] is True
    assert session["dead_reason"] == sessions.CONTINUITY_DEAD_REASON == "continuity_broken"
    assert "cumulative_lost_ms=16000" in session["continuity_broken_reason"]
    revealed = sessions.reveal(session["session_id"], 0, now_ms=16100)
    assert (revealed["error"], revealed["dead_reason"]) == ("session_dead", "continuity_broken")
    assert sessions.begin_action_verify(session, 0, 1, received_ms=16200) == (None, "session_dead")


def test_gap_time_and_no_face_time_add_up():
    _, session = _fresh_session(prompt_count=1)
    sessions.check_monitor_continuity(session, [0, 9000], [True, True])  # 9 s gap
    assert session["continuity_gap_ms"] == 9000
    # Then faceless heartbeats a second apart: 6 s more is exactly 15 s,
    # which is still allowed; one more second ends the session.
    for ts in range(10000, 16000, 1000):
        sessions.check_monitor_continuity(session, [ts], [False])
    assert session["continuity_no_face_ms"] == 6000
    assert sessions.continuity_lost_ms(session) == 15000
    assert session["dead_reason"] is None
    sessions.check_monitor_continuity(session, [16000], [False])
    assert session["dead_reason"] == "continuity_broken"


def test_a_retried_step_starts_with_continuity_cleared():
    session_id, session = _revealed_session()
    sessions.check_monitor_continuity(session, [0, 5000], [True, True])
    assert sessions.step_continuity_failure(session, 0) is not None
    # The lost attempt is abandoned at once (no waiting out its window) and
    # the retry draws a new action with a clean slate.
    first = session["prompts"][0]
    retry = sessions.reveal(session_id, 0, now_ms=5100)
    assert retry["attempt"] == 2
    assert sessions._base_action(retry["prompt"]) != sessions._base_action(first)
    assert sessions.step_continuity_failure(session, 0) is None


def test_a_continuity_break_keeps_completed_steps():
    session_id, session = _fresh_session(prompt_count=2)
    session["prompts"][:] = ["blink_smile", "smile_nod"]
    sessions.reveal(session_id, 0, now_ms=0)
    sessions.begin_action_verify(session, 0, 1, received_ms=500)
    sessions.finish_action_attempt(session, 0, True)
    sessions.reveal(session_id, 1, now_ms=1000)

    sessions.check_monitor_continuity(session, [1000, 7000], [True, True])
    assert session["action_passed"][0] is True
    assert sessions.step_continuity_failure(session, 0) is None
    assert sessions.step_continuity_failure(session, 1).startswith("monitor_gap")


def test_head_turn_window_excuses_one_faceless_heartbeat_only():
    _, session = _fresh_session(prompt_count=1)
    session["prompts"][0] = "nod_turn_left"
    revealed = sessions.reveal(session["session_id"], 0, now_ms=1000)
    assert sessions.is_head_movement_prompt(revealed["prompt"])

    # Inside the window: the first faceless heartbeat is excused, later ones count.
    sessions.check_monitor_continuity(session, [1500, 2500, 3500], [False, False, False])
    assert sessions.step_continuity_failure(session, 0) is None
    assert session["monitor_consecutive_no_face"] == 2
    sessions.check_monitor_continuity(session, [4500, 5500, 6500], [False] * 3)
    _assert_step_failed_not_session(session, "consecutive_no_face")


def test_no_face_loss_is_excused_outside_a_head_turn_window():
    _, session = _fresh_session(prompt_count=1)
    session["prompts"][0] = "nod_turn_left"
    sessions.reveal(session["session_id"], 0, now_ms=1000)
    window_end = 1000 + sessions.action_response_window_ms("nod_turn_left")
    after = [window_end + 100 * (n + 1) for n in range(sessions.CONTINUITY_MAX_CONSECUTIVE_NO_FACE)]
    sessions.check_monitor_continuity(session, after, [False] * len(after))
    _assert_step_failed_not_session(session, "consecutive_no_face")


def test_non_head_movement_actions_get_no_face_loss_window():
    _, session = _fresh_session(prompt_count=1)
    session["prompts"][0] = "blink_smile"
    sessions.reveal(session["session_id"], 0, now_ms=1000)
    assert session["face_loss_windows"] == []
    assert not sessions.is_head_movement_prompt("move_closer")
    assert sessions.is_head_movement_prompt("open_mouth_nod")
    assert sessions.is_head_movement_prompt("smile_turn_right")


def test_an_unprocessed_heartbeat_is_an_arrival_not_a_missing_face():
    _, session = _fresh_session(prompt_count=1)
    sessions.check_monitor_continuity(session, [0], [False])
    sessions.note_unprocessed_heartbeat(session, 3000)
    sessions.note_unprocessed_heartbeat(session, 6000)
    assert session["monitor_consecutive_no_face"] == 1
    assert session["last_monitor_ts"] == 6000
    assert session["continuity_broken"] is False


# ── A second face on the heartbeat (finding F) ──────────────────────────────

def test_multiple_faces_streak_is_two_heartbeats_by_default():
    assert sessions.CONTINUITY_MAX_CONSECUTIVE_MULTIPLE_FACES == 2


def test_one_stray_second_face_heartbeat_is_tolerated():
    _, session = _revealed_session()
    sessions.check_monitor_continuity(session, [0, 1000, 2000], [True] * 3, [2, 1, 2])
    assert sessions.step_continuity_failure(session, 0) is None
    assert session["monitor_consecutive_multiple_faces"] == 1


def test_two_second_face_heartbeats_in_a_row_fail_the_step_not_the_session():
    _, session = _revealed_session()
    sessions.check_monitor_continuity(session, [0], [True], [2])
    sessions.check_monitor_continuity(session, [1000], [True], [2])
    _assert_step_failed_not_session(session, "multiple_faces count=2")
    # The streak starts over for the retried step.
    assert session["monitor_consecutive_multiple_faces"] == 0


def test_second_faces_between_steps_fail_no_step_and_never_end_the_session():
    _, session = _fresh_session(prompt_count=1)
    sessions.check_monitor_continuity(session, [0, 1000, 2000], [True] * 3, [2, 2, 2])
    assert sessions.step_continuity_failure(session, 0) is None
    assert session["continuity_broken"] is False
    assert session["dead_reason"] is None


def test_an_unprocessed_heartbeat_neither_extends_nor_resets_the_streak():
    _, session = _revealed_session()
    sessions.check_monitor_continuity(session, [0], [True], [2])
    sessions.note_unprocessed_heartbeat(session, 500)
    assert session["monitor_consecutive_multiple_faces"] == 1
    sessions.check_monitor_continuity(session, [1000], [True], [2])
    _assert_step_failed_not_session(session, "multiple_faces")


def test_callers_without_face_counts_are_unchanged():
    _, session = _revealed_session()
    sessions.check_monitor_continuity(session, [0, 1000, 2000], [True] * 3)
    assert session["monitor_consecutive_multiple_faces"] == 0
    assert sessions.step_continuity_failure(session, 0) is None
