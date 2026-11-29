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
from api import face_utils
from auth_jwt import issue_token
from test_support import reveal_for_verify


PHONE = "9000000071"


def _session():
    session_id, session = sessions.create_session(phone=PHONE, prompt_count=1)
    session["participant_id"] = "member-continuity"
    session["enrollment_consent"] = {
        "version": main.ENROLLMENT_CONSENT_VERSION,
        "consented_at": datetime.now(timezone.utc),
    }
    return session_id, session


def _client(monkeypatch, landmarks=lambda _frame: [object()]):
    users = mongo._InMemoryCollection()
    users.insert_one({"phone": PHONE, "member_id": "member-continuity"})
    monkeypatch.setattr(main, "users_collection", users)
    monkeypatch.setattr(main, "_decode_frame", lambda _data: np.zeros((8, 8, 3), np.uint8))
    monkeypatch.setattr(main.cv_engine, "extract_landmarks", landmarks)
    monkeypatch.setattr(main.ml_signals, "compute_encoding", lambda _frame: [0.0] * 128)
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


def test_the_monitor_skips_its_identity_sample_while_dlib_is_busy(monkeypatch):
    session_id, session = _session()
    client, headers = _client(monkeypatch)
    encoded = []
    monkeypatch.setattr(main.ml_signals, "compute_encoding",
                        lambda _frame: encoded.append(1) or [0.0] * 128)
    try:
        with face_utils._FACE_ENCODING_LOCK:
            started = time.perf_counter()
            flags = _heartbeat(client, headers, session_id)
            elapsed = time.perf_counter() - started
        assert encoded == []           # skipped, not waited for
        assert elapsed < 1.0
        assert flags["face_present"] is True
        _heartbeat(client, headers, session_id)
        assert encoded == [1]          # taken on the next heartbeat
    finally:
        sessions.SESSIONS.pop(session_id, None)


def test_a_real_camera_gap_still_breaks_continuity_and_says_why(monkeypatch, caplog):
    session_id, session = _session()
    client, headers = _client(monkeypatch)
    try:
        _heartbeat(client, headers, session_id)
        session["last_monitor_ts"] -= sessions.CONTINUITY_GAP_MS + 1000
        flags = _heartbeat(client, headers, session_id)
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert flags["continuity_ok"] is False
    assert session["continuity_broken_reason"].startswith("monitor_gap gap_ms=")
    assert any("Enrollment continuity broken" in r.getMessage() for r in caplog.records)
