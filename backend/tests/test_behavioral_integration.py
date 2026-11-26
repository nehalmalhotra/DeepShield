"""The behavioural risk indicator on this branch is ADVISORY ONLY: it is
measured and reported, and never changes a badge, a challenge, a join or an
enrollment. Mocked CV and encoder; synthetic landmarks."""
import time
import uuid

import numpy as np
import pytest
from fastapi.testclient import TestClient

import api.main as main
import escalation
import sessions
from _helpers import BASELINE, FRAME, encoding_at_distance, patch_encoder
from test_behavioral_features import _landmarks

A = [0.1] * 128
A_NEAR = [0.11] * 128


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.delenv("DEBUG_METRICS", raising=False)
    main.CALL_TOKENS.clear()
    yield
    main.CALL_TOKENS.clear()


# ── Live: the monitor socket ────────────────────────────────────────────────

def _token(token="beh-tok"):
    main.CALL_TOKENS[token] = {
        "phone": "9555500091", "member_id": "mid-beh", "name": "Bea",
        "room_id": None, "created": time.time(), "baseline": BASELINE,
        "tracker": escalation.EscalationTracker(),
        "challenge_prompt": None, "challenge_started_at": None, "revoked": False,
        "behavioral_baseline": None,
    }
    return token


def _frame(seq):
    return {"type": "frame", "frame": FRAME, "frame_id": f"live-{seq}",
            "frame_sequence": seq, "monotonic_timestamp_ms": 1000.0 + 500 * seq}


@pytest.fixture
def live(monkeypatch):
    patch_encoder(monkeypatch, encoding_at_distance(0.3))
    monkeypatch.setattr(main.cv_engine, "extract_landmarks", lambda frame: _landmarks())


def test_elevated_behavioural_risk_never_changes_the_badge(monkeypatch, live):
    monkeypatch.setattr(main, "_behavioral_risk_message", lambda call_session: {
        "type": "behavioral_risk", "status": "elevated_risk", "risk": 0.99,
        "coverage": 1.0, "missing_features": [], "reason_codes": ["test"],
    })
    token = _token()
    with TestClient(main.app).websocket_connect(f"/call/monitor?token={token}") as ws:
        ws.receive_json()
        ws.send_json(_frame(0))
        status = ws.receive_json()
        assert (status["type"], status["state"]) == ("status", "green")
        risk = ws.receive_json()
        assert (risk["type"], risk["status"]) == ("behavioral_risk", "elevated_risk")
        # More frames: green statuses only (the indicator is rate-limited),
        # no challenge, no state change.
        for seq in range(1, 6):
            ws.send_json(_frame(seq))
            status = ws.receive_json()
            assert (status["type"], status["state"]) == ("status", "green")
    tracker = main.CALL_TOKENS[token]["tracker"]
    assert tracker.state == escalation.GREEN
    assert tracker.challenge_pending is False


def test_frames_without_behavioural_metadata_get_no_indicator(live):
    token = _token()
    with TestClient(main.app).websocket_connect(f"/call/monitor?token={token}") as ws:
        ws.receive_json()
        for _ in range(3):
            ws.send_json({"type": "frame", "frame": FRAME})
            assert ws.receive_json()["type"] == "status"


def test_no_established_baseline_reports_insufficient(live):
    token = _token()
    with TestClient(main.app).websocket_connect(f"/call/monitor?token={token}") as ws:
        ws.receive_json()
        ws.send_json(_frame(0))
        assert ws.receive_json()["type"] == "status"
        risk = ws.receive_json()
    assert risk["type"] == "behavioral_risk"
    assert risk["status"] == "insufficient"
    assert risk["risk"] is None


def test_a_failing_indicator_is_swallowed(monkeypatch, live):
    def boom(*args, **kwargs):
        raise RuntimeError("accumulator broke")

    monkeypatch.setattr(main.sessions, "process_live_behavioral_frame", boom)
    token = _token()
    with TestClient(main.app).websocket_connect(f"/call/monitor?token={token}") as ws:
        ws.receive_json()
        ws.send_json(_frame(0))
        assert ws.receive_json()["state"] == "green"
        ws.send_json(_frame(1))
        nxt = ws.receive_json()
    assert (nxt["type"], nxt["state"]) == ("status", "green")


def test_bad_faces_still_escalate_with_the_indicator_running(monkeypatch, live):
    patch_encoder(monkeypatch, encoding_at_distance(0.8))
    token = _token()
    with TestClient(main.app).websocket_connect(f"/call/monitor?token={token}") as ws:
        ws.receive_json()
        states = []
        for seq in range(escalation.TRIGGER_COUNT):
            ws.send_json(_frame(seq))
            msg = ws.receive_json()
            while msg["type"] != "status":
                msg = ws.receive_json()
            states.append(msg["state"])
    assert states[-1] == "red"


# ── Enrollment: the profile is committed with, never instead of, the face ────

@pytest.fixture
def enc(monkeypatch):
    state = {"value": A}
    monkeypatch.setattr(main, "_decode_frame", lambda d: np.zeros((48, 64, 3), np.uint8))
    monkeypatch.setattr(main.cv_engine, "extract_landmarks", lambda f: _landmarks())
    monkeypatch.setattr(main.cv_engine, "validate_prompt", lambda *a, **k: True)
    monkeypatch.setattr(main, "_compute_reaction_ms", lambda *a, **k: 400)
    monkeypatch.setattr(main.ml_signals, "compute_encoding", lambda f: state["value"])
    return state


def _user(face_encoding=None):
    phone = "+91" + str(uuid.uuid4().int)[:10]
    record = {"phone": phone, "name": "Beh", "member_id": uuid.uuid4().hex[:12]}
    if face_encoding is not None:
        record["face_encoding"] = list(face_encoding)
    main.users_collection.insert_one(record)
    return phone


def _session(phone):
    sid, session = sessions.create_session(phone=phone, prompt_count=3)
    main._do_enrollment_consent(sid, phone, True)
    return sid, session


def _prompt(phone, sid, index):
    return main._do_verify_prompt(phone, sid, index, ["f"] * 10,
                                  list(range(0, 1500, 150)), [], [], None)


def _stored(phone):
    return main.users_collection.find_one({"phone": phone})


def test_prompt_results_carry_attempt_numbers(enc):
    phone = _user()
    sid, session = _session(phone)
    _prompt(phone, sid, 0)
    assert session["prompt_results_by_index"][0]["attempt_number"] == 1
    _prompt(phone, sid, 0)                       # a retry of the same prompt
    assert session["prompt_results_by_index"][0]["attempt_number"] == 2


def test_face_baseline_is_committed_even_if_the_profile_cannot_be_built(monkeypatch, enc):
    def broken(*a, **k):
        raise ValueError("profile broke")

    monkeypatch.setattr(main, "build_behavioral_profile", broken)
    phone = _user()
    sid, _ = _session(phone)
    for i in range(3):
        resp = _prompt(phone, sid, i)
    assert resp["detail"] == "Baseline enrolled"
    user = _stored(phone)
    assert user["face_encoding"]
    assert "behavioral_profile" not in user


def test_the_profile_is_stored_with_the_baseline(monkeypatch, enc):
    monkeypatch.setattr(main, "build_behavioral_profile",
                        lambda session, sid, previous_profile=None, created_at=None:
                        {"version": 1, "status": "provisional", "sessions_count": 1})
    phone = _user()
    sid, _ = _session(phone)
    for i in range(3):
        _prompt(phone, sid, i)
    assert _stored(phone)["behavioral_profile"]["status"] == "provisional"


def test_a_failed_session_stores_no_profile(monkeypatch, enc):
    calls = []
    monkeypatch.setattr(main, "build_behavioral_profile",
                        lambda *a, **k: calls.append(1) or {"version": 1})
    monkeypatch.setattr(main.cv_engine, "validate_prompt", lambda *a, **k: False)
    phone = _user()
    sid, _ = _session(phone)
    for i in range(3):
        _prompt(phone, sid, i)
    user = _stored(phone)
    assert "behavioral_profile" not in user and not user.get("face_encoding")
    assert calls == []


def test_reverification_appends_the_profile_and_never_touches_the_face(monkeypatch, enc):
    seen = {}

    def build(session, sid, previous_profile=None, created_at=None):
        seen["previous"] = previous_profile
        return {"version": 1, "status": "provisional", "sessions_count": 2}

    monkeypatch.setattr(main, "build_behavioral_profile", build)
    phone = _user(face_encoding=A)
    main.users_collection.update_one({"phone": phone}, {"$set": {
        "behavioral_profile": {"version": 1, "sessions_count": 1}}})
    enc["value"] = A_NEAR
    sid, _ = _session(phone)
    for i in range(3):
        _prompt(phone, sid, i)
    user = _stored(phone)
    assert user["face_encoding"] == A
    assert user["behavioral_profile"]["sessions_count"] == 2
    assert seen["previous"] == {"version": 1, "sessions_count": 1}


def test_the_real_profile_builder_accepts_this_branchs_enrollment_data(enc):
    """No mock of build_behavioral_profile: the attempts recorded by
    _do_verify_prompt are what deepshield-updates' builder expects."""
    phone = _user()
    sid, _ = _session(phone)
    for i in range(3):
        assert _prompt(phone, sid, i)["ok"] is True
    profile = _stored(phone).get("behavioral_profile")
    assert profile is not None
    assert profile["sessions_count"] == 1
    assert profile["status"] == "provisional"   # one session never establishes
