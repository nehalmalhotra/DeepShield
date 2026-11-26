"""Enrollment persists a face baseline only after the WHOLE session passes,
matches later prompts against earlier ones, and never overwrites an existing
baseline. cv_engine / decoding / the encoder are stubbed: this tests the
orchestration in _do_verify_prompt, not the models."""
import uuid

import numpy as np
import pytest

import api.main as main
import sessions

A = [0.1] * 128
A_NEAR = [0.11] * 128   # L2 from A ~= 0.11 -> same person
B = [0.2] * 128         # L2 from A ~= 1.13 -> different person


@pytest.fixture
def enc(monkeypatch):
    monkeypatch.setenv("DEBUG_METRICS", "0")
    state = {"value": A, "calls": 0}

    def fake_encode(frame):
        state["calls"] += 1
        return state["value"]

    monkeypatch.setattr(main, "_decode_frame", lambda d: np.zeros((48, 64, 3), np.uint8))
    monkeypatch.setattr(main.cv_engine, "extract_landmarks", lambda f: [(0.5, 0.5, 0.0)] * 478)
    monkeypatch.setattr(main.cv_engine, "validate_prompt", lambda *a, **k: True)
    monkeypatch.setattr(main, "_compute_reaction_ms", lambda *a, **k: 400)
    monkeypatch.setattr(main.ml_signals, "compute_encoding", fake_encode)
    return state


def _new_user(face_encoding=None):
    phone = "+91" + str(uuid.uuid4().int)[:10]
    record = {"phone": phone, "name": "Test User", "member_id": uuid.uuid4().hex[:12]}
    if face_encoding is not None:
        record["face_encoding"] = list(face_encoding)
    main.users_collection.insert_one(record)
    return phone


def _consented_session(phone, prompt_count=3):
    """An enrollment session the user has consented to (POST /enroll/consent)."""
    sid, session = sessions.create_session(phone=phone, prompt_count=prompt_count)
    main._do_enrollment_consent(sid, phone, True)
    return sid, session


def _prompt(phone, session_id, index, n_frames=10):
    return main._do_verify_prompt(
        phone, session_id, index,
        ["frame"] * n_frames, list(range(0, n_frames * 150, 150)),
        [], [], None,
    )


def _stored(phone):
    return main.users_collection.find_one({"phone": phone}).get("face_encoding")


def test_baseline_is_written_only_at_the_last_prompt_as_the_mean(enc):
    phone = _new_user()
    sid, _ = _consented_session(phone)

    for i, value in enumerate([A, A_NEAR]):
        enc["value"] = value
        assert _prompt(phone, sid, i)["ok"] is True
        assert not _stored(phone), "baseline persisted before the session finished"

    enc["value"] = A
    resp = _prompt(phone, sid, 2)
    assert resp["ok"] is True
    assert resp["detail"] == "Baseline enrolled"
    expected = (0.1 + 0.11 + 0.1) / 3
    assert _stored(phone) == pytest.approx([expected] * 128)


def test_failed_session_integrity_leaves_the_user_unenrolled(enc):
    phone = _new_user()
    sid, session = _consented_session(phone)
    assert _prompt(phone, sid, 0)["ok"] is True
    assert _prompt(phone, sid, 1)["ok"] is True

    session["identity_inconsistent"] = True   # as if the monitor check had fired
    resp = _prompt(phone, sid, 2)
    assert resp["ok"] is False
    assert resp["detail"] == "session_integrity_failed"
    assert not _stored(phone)


def test_face_swap_between_prompts_fails_and_nothing_is_enrolled(enc):
    phone = _new_user()
    sid, _ = _consented_session(phone)
    assert _prompt(phone, sid, 0)["ok"] is True

    enc["value"] = B
    resp = _prompt(phone, sid, 1)
    assert resp["ok"] is False
    assert resp["face_match"] is False
    assert resp["distance"] > sessions.IDENTITY_MAX_DISTANCE

    enc["value"] = A
    _prompt(phone, sid, 2)
    assert not _stored(phone), "a session with a failed prompt must not enroll"


def test_enrolled_user_is_matched_against_stored_and_never_overwritten(enc):
    phone = _new_user(face_encoding=A)
    sid, _ = _consented_session(phone)

    enc["value"] = B
    resp = _prompt(phone, sid, 0)
    assert resp["ok"] is False
    assert resp["detail"] == "Face match failed"

    enc["value"] = A_NEAR
    for i in (1, 2):
        assert _prompt(phone, sid, i)["face_match"] is True
    assert _stored(phone) == A


def test_no_single_face_fails_the_prompt(enc):
    phone = _new_user()
    sid, _ = _consented_session(phone)
    enc["value"] = None
    resp = _prompt(phone, sid, 0)
    assert resp["ok"] is False
    assert resp["detail"] == "No single face detected for face match"
    assert not _stored(phone)


def test_each_prompt_encodes_at_most_three_frames(enc):
    phone = _new_user()
    sid, _ = _consented_session(phone)
    _prompt(phone, sid, 0, n_frames=20)
    assert enc["calls"] == main.ENROLL_ENCODE_FRAMES == 3


def test_sample_evenly_includes_both_ends():
    assert main._sample_evenly(list(range(10)), 3) == [0, 4, 9]
    assert main._sample_evenly(list(range(20)), 3) == [0, 9, 19]
    assert main._sample_evenly([1, 2], 3) == [1, 2]
    assert main._sample_evenly(list(range(7)), 1) == [3]


# ── Consent ──────────────────────────────────────────────────────────────────
def test_prompt_without_consent_is_refused_and_nothing_is_processed(enc):
    phone = _new_user()
    sid, _ = sessions.create_session(phone=phone, prompt_count=3)
    resp = _prompt(phone, sid, 0)
    assert resp == {"ok": False, "detail": "enrollment_consent_required"}
    assert enc["calls"] == 0


def test_consent_must_be_true(enc):
    phone = _new_user()
    sid, _ = sessions.create_session(phone=phone, prompt_count=3)
    with pytest.raises(main.HTTPException) as exc:
        main._do_enrollment_consent(sid, phone, False)
    assert exc.value.status_code == 400


def test_consent_is_stored_with_the_baseline(enc):
    phone = _new_user()
    sid, _ = _consented_session(phone)
    for i in range(3):
        assert _prompt(phone, sid, i)["ok"] is True
    user = main.users_collection.find_one({"phone": phone})
    assert user["enrollment_consent"]["version"] == main.ENROLLMENT_CONSENT_VERSION
    assert user["face_encoding"]


def test_consent_after_the_baseline_is_committed_is_rejected(enc):
    phone = _new_user()
    sid, _ = _consented_session(phone)
    for i in range(3):
        _prompt(phone, sid, i)
    with pytest.raises(main.HTTPException) as exc:
        main._do_enrollment_consent(sid, phone, True)
    assert exc.value.status_code == 409


def test_consent_route_checks_session_owner(enc):
    from fastapi.testclient import TestClient
    from auth_jwt import issue_token
    owner, other = _new_user(), _new_user()
    sid, _ = sessions.create_session(phone=owner, prompt_count=3)
    client = TestClient(main.app)
    response = client.post(
        "/enroll/consent",
        headers={"Authorization": f"Bearer {issue_token(other)}"},
        json={"session_id": sid, "consent": True},
    )
    assert response.status_code == 403
    response = client.post(
        "/enroll/consent",
        headers={"Authorization": f"Bearer {issue_token(owner)}"},
        json={"session_id": sid, "consent": True},
    )
    assert response.status_code == 200 and response.json()["ok"] is True
