"""Regression: a genuine user failed the last action prompt with
session_integrity_failed (continuity_ok=False) because /enroll/monitor
heartbeats were blocked behind verify-prompt and stamped late.

Server log evidence (backend/logs/server.log): every verify-prompt carried
36-41 frames; the monitor request opened right after each verify-prompt
completed only once that prompt's ~40-frame MediaPipe loop had finished,
because the loop held session["behavioral_lock"] and the heartbeat took its
timestamp only after acquiring that lock. A wait over CONTINUITY_GAP_MS (4 s)
looked like a camera gap and broke continuity for the rest of the session.
"""
import threading
import time
from datetime import datetime, timezone

import numpy as np
from fastapi.testclient import TestClient

import api.main as main
import database.mongo as mongo
import sessions
from auth_jwt import issue_token
from test_support import reveal_for_verify, stub_encoder, stub_mediapipe


PHONE = "+919000000071"


def _session():
    session_id, session = sessions.create_session(phone=PHONE, prompt_count=1)
    session["participant_id"] = "member-continuity"
    session["enrollment_consent"] = {
        "version": main.ENROLLMENT_CONSENT_VERSION,
        "consented_at": datetime.now(timezone.utc),
    }
    return session_id, session


def _face_points(_frame=None):
    import cv_engine

    return [cv_engine.Point(0.2, 0.2, 0.0), cv_engine.Point(0.8, 0.8, 0.0)]


def _client(monkeypatch, landmarks=_face_points):
    users = mongo._InMemoryCollection()
    users.insert_one({"phone": PHONE, "member_id": "member-continuity"})
    monkeypatch.setattr(main, "users_collection", users)
    monkeypatch.setattr(main, "_decode_frame", lambda _data: np.zeros((8, 8, 3), np.uint8))
    stub_mediapipe(monkeypatch, landmarks)
    stub_encoder(monkeypatch, lambda _frame: [0.0] * 128)
    return TestClient(main.app), {"Authorization": f"Bearer {issue_token(PHONE)}"}


def _heartbeat(client, headers, session_id):
    response = client.post(
        "/enroll/monitor", headers=headers,
        json={"session_id": session_id, "frame": "frame"},
    )
    assert response.status_code == 200, response.json()
    return response.json()


def test_a_heartbeat_waiting_on_the_session_lock_is_stamped_on_arrival(monkeypatch):
    session_id, session = _session()
    client, headers = _client(monkeypatch)
    try:
        _heartbeat(client, headers, session_id)
        first = session["last_monitor_ts"]
        monkeypatch.setattr(sessions, "CONTINUITY_GAP_MS", 300)

        # Something else holds the session lock longer than the gap limit.
        held = threading.Event()

        def hold():
            with session["behavioral_lock"]:
                held.set()
                time.sleep(0.6)

        holder = threading.Thread(target=hold)
        holder.start()
        held.wait(2)
        time.sleep(0.05)
        flags = _heartbeat(client, headers, session_id)
        holder.join()
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert session["last_monitor_ts"] - first < 300
    assert flags["continuity_ok"] is True


def test_verify_prompt_does_not_hold_the_session_lock_across_face_mesh(monkeypatch):
    session_id, session = _session()
    lock_free_during_mesh = []

    def landmarks(_frame):
        # From another thread, the session lock must be free while MediaPipe
        # runs on a prompt frame.
        def probe():
            acquired = session["behavioral_lock"].acquire(timeout=0.2)
            if acquired:
                session["behavioral_lock"].release()
            lock_free_during_mesh.append(acquired)

        thread = threading.Thread(target=probe)
        thread.start()
        thread.join()
        return None

    client, headers = _client(monkeypatch, landmarks)
    try:
        timing = reveal_for_verify(main, PHONE, session_id, 0, 3)
        client.post("/enroll/verify-prompt", headers=headers, json={
            "session_id": session_id, "prompt_index": 0,
            "frames": ["a", "b", "c"], "timestamps": [0, 150, 300],
            "monitor_frames": [], "monitor_timestamps": [],
            "reveal_shown_at": None,
            "monotonic_timestamps": timing["monotonic_timestamps"],
            "reveal_received_monotonic_ms": timing["reveal_received_monotonic_ms"],
            "attempt_number": timing["attempt_number"],
        })
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert lock_free_during_mesh and all(lock_free_during_mesh)


def test_a_heartbeat_never_waits_for_its_dlib_identity_sample(monkeypatch):
    """The identity sample runs on the face worker: even while dlib is stuck
    the heartbeat answers at once, and the sample lands afterwards, encoded
    at MediaPipe's box."""
    session_id, session = _session()
    client, headers = _client(monkeypatch)
    release = threading.Event()
    boxes = []

    def slow_encoder(_frame, box):
        assert release.wait(5)
        boxes.append(box)
        return [0.0] * 128

    monkeypatch.setattr(main.ml_signals, "compute_encoding_at", slow_encoder)
    try:
        started = time.perf_counter()
        flags = _heartbeat(client, headers, session_id)
        elapsed = time.perf_counter() - started
        assert elapsed < 1.0
        assert flags["face_present"] is True
        assert session["monitor_encodings"] == []
        # The session lock is free while the worker is blocked in dlib.
        assert session["behavioral_lock"].acquire(timeout=0.5)
        session["behavioral_lock"].release()

        release.set()
        main._FACE_WORK_EXECUTOR.submit(lambda: None).result(timeout=5)
        assert session["monitor_encodings"] == [[0.0] * 128]
        assert boxes == [(1, 7, 7, 1)]
    finally:
        release.set()
        sessions.SESSIONS.pop(session_id, None)


def test_heartbeats_log_a_visible_timing_line(monkeypatch, caplog):
    session_id, session = _session()
    client, headers = _client(monkeypatch)
    caplog.set_level("INFO", logger="deepshield.enrollment")
    try:
        _heartbeat(client, headers, session_id)
        _heartbeat(client, headers, session_id)
    finally:
        sessions.SESSIONS.pop(session_id, None)

    lines = [r for r in caplog.records if "ENROLL_MONITOR " in r.getMessage()]
    assert len(lines) == 2
    assert lines[0].levelname == "INFO"
    assert "gap_ms=-" in lines[0].getMessage()
    assert "gap_ms=" in lines[1].getMessage() and "continuity_ok=True" in lines[1].getMessage()
    # It goes through a logger with its own stderr handler, so it reaches
    # server.log under uvicorn's default logging config.
    assert sessions.ENROLL_LOGGER.handlers
    assert sessions.ENROLL_LOGGER.getEffectiveLevel() <= 20


def test_a_real_camera_gap_fails_the_step_in_progress_and_says_why(monkeypatch, caplog):
    session_id, session = _session()
    client, headers = _client(monkeypatch)
    try:
        _heartbeat(client, headers, session_id)
        sessions.reveal(session_id, 0)
        session["last_monitor_ts"] -= sessions.CONTINUITY_GAP_MS + 1000
        flags = _heartbeat(client, headers, session_id)
    finally:
        sessions.SESSIONS.pop(session_id, None)

    # Only the step fails; the session goes on.
    assert flags["continuity_ok"] is True
    assert flags["session_dead"] is False
    assert flags["continuity_lost_steps"] == [0]
    assert flags["continuity_lost_ms"] > sessions.CONTINUITY_GAP_MS
    assert sessions.step_continuity_failure(session, 0).startswith("monitor_gap gap_ms=")
    assert any(
        "ENROLL_CONTINUITY_STEP_FAIL" in r.getMessage() and "failed_steps=0" in r.getMessage()
        for r in caplog.records
    )


def test_missing_camera_frame_breaks_continuity_immediately(monkeypatch):
    session_id, session = _session()
    client, headers = _client(monkeypatch)
    try:
        response = client.post(
            "/enroll/monitor", headers=headers,
            json={"session_id": session_id, "frame": None},
        )
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert response.status_code == 400
    assert response.json()["detail"] == "monitor_frame_missing"
    assert session["continuity_broken"] is True
    assert session["continuity_broken_reason"] == "monitor_frame_missing"


def test_consecutive_missing_faces_fail_the_step_in_progress(monkeypatch):
    session_id, session = _session()
    client, headers = _client(monkeypatch, landmarks=lambda _frame: None)
    # A prompt that excuses no missing face: a randomly drawn occlusion or
    # head-turn/nod would excuse some of them and make this test flaky.
    session["prompts"][0] = "blink_smile"
    try:
        sessions.reveal(session_id, 0)
        for _ in range(sessions.CONTINUITY_MAX_CONSECUTIVE_NO_FACE):
            flags = _heartbeat(client, headers, session_id)
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert flags["continuity_ok"] is True
    assert flags["session_dead"] is False
    assert flags["continuity_lost_steps"] == [0]
    assert sessions.step_continuity_failure(session, 0).startswith("consecutive_no_face count=5")


# ── heartbeats never compete with step processing (item 3) ─────────────────

def test_heartbeats_have_their_own_slot_while_steps_hold_every_frame_slot(monkeypatch):
    import security_limits

    session_id, session = _session()
    client, headers = _client(monkeypatch)
    # Every step-processing slot is taken (steps in flight).
    monkeypatch.setattr(security_limits, "_frame_processing_slots", threading.BoundedSemaphore(1))
    security_limits._frame_processing_slots.acquire()
    try:
        flags = _heartbeat(client, headers, session_id)
    finally:
        security_limits._frame_processing_slots.release()
        sessions.SESSIONS.pop(session_id, None)

    assert flags["face_present"] is True
    assert "skipped" not in flags


def test_a_busy_heartbeat_is_an_arrival_never_a_gap_or_a_missing_face(monkeypatch):
    import security_limits

    session_id, session = _session()
    client, headers = _client(monkeypatch, landmarks=lambda _frame: None)
    monkeypatch.setattr(sessions, "CONTINUITY_GAP_MS", 300)
    try:
        _heartbeat(client, headers, session_id)          # no face: count 1
        assert session["monitor_consecutive_no_face"] == 1
        busy = threading.BoundedSemaphore(1)
        busy.acquire()
        monkeypatch.setattr(security_limits, "_heartbeat_slots", busy)
        # Busy heartbeats keep arriving for longer than the gap limit.
        for _ in range(4):
            time.sleep(0.2)
            result = _heartbeat(client, headers, session_id)
            assert result["skipped"] == "busy"
            assert result["face_present"] is None
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert session["continuity_broken"] is False
    assert session["dead_reason"] is None
    assert session["monitor_consecutive_no_face"] == 1   # unchanged by busy ones


def test_a_rate_limited_heartbeat_still_counts_as_an_arrival(monkeypatch):
    session_id, session = _session()
    client, headers = _client(monkeypatch)
    monkeypatch.setattr(sessions, "CONTINUITY_GAP_MS", 300)
    real_budget = main._consume_http_frame_budget

    def budget(principal, frames):
        if principal.startswith("jwt-heartbeat:") and session.get("last_monitor_ts"):
            raise main.HTTPException(status_code=429, detail="frame_rate_limit_exceeded")
        return real_budget(principal, frames)

    monkeypatch.setattr(main, "_consume_http_frame_budget", budget)
    try:
        _heartbeat(client, headers, session_id)
        for _ in range(4):
            time.sleep(0.2)
            response = client.post(
                "/enroll/monitor", headers=headers,
                json={"session_id": session_id, "frame": "frame"},
            )
            assert response.status_code == 429
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert session["continuity_broken"] is False


def test_heartbeats_use_their_own_frame_budget(monkeypatch):
    session_id, session = _session()
    client, headers = _client(monkeypatch)
    principals = []
    real_budget = main._consume_http_frame_budget
    monkeypatch.setattr(
        main, "_consume_http_frame_budget",
        lambda principal, frames: (principals.append(principal), real_budget(principal, frames))[1],
    )
    try:
        _heartbeat(client, headers, session_id)
    finally:
        sessions.SESSIONS.pop(session_id, None)
    assert principals == [f"jwt-heartbeat:{PHONE}"]


# ── too much lost time in total ends the session ────────────────────────────

def test_cumulative_lost_time_ends_the_session_and_the_heartbeat_says_so(monkeypatch):
    session_id, session = _session()
    client, headers = _client(monkeypatch, landmarks=lambda _frame: None)
    try:
        _heartbeat(client, headers, session_id)
        # 14.5 s already lost; one more faceless second goes over 15 s.
        session["continuity_gap_ms"] = 14500.0
        session["last_monitor_ts"] -= 1000
        flags = _heartbeat(client, headers, session_id)
        reveal = main._do_reveal(session_id, 0, PHONE)
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert flags["continuity_ok"] is False
    assert (flags["session_dead"], flags["dead_reason"]) == (True, "continuity_broken")
    assert "cumulative_lost_ms=" in flags["continuity_reason"]
    assert (reveal["error"], reveal["dead_reason"]) == ("session_dead", "continuity_broken")
