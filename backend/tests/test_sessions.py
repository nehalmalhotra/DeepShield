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


def test_continuity_flags_large_gap():
    _, session = _fresh_session()
    timestamps = [0, 1000, 6000]  # gap of 5000ms > 4000ms threshold
    present = [True, True, True]
    sessions.check_monitor_continuity(session, timestamps, present)
    assert session["continuity_broken"] is True


def test_continuity_flags_large_gap_between_monitor_heartbeats():
    _, session = _fresh_session()
    sessions.check_monitor_continuity(session, [0], [True])
    sessions.check_monitor_continuity(session, [4001], [True])

    assert session["continuity_broken"] is True


def test_continuity_flags_consecutive_no_face():
    _, session = _fresh_session()
    timestamps = [0, 100, 200, 300]
    present = [True, False, False, False]
    sessions.check_monitor_continuity(session, timestamps, present)
    assert session["continuity_broken"] is True


def test_continuity_tracks_no_face_streak_across_batches():
    _, session = _fresh_session()
    sessions.check_monitor_continuity(session, [0], [False])
    sessions.check_monitor_continuity(session, [1000], [False])
    assert session["continuity_broken"] is False

    sessions.check_monitor_continuity(session, [2000], [False])
    assert session["continuity_broken"] is True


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
