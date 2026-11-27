"""/call/join-verify compares the caller's frames to the enrolled baseline.

The dlib encoder is mocked (no real faces): each test decides what face, if
any, the encoder "sees" in the submitted frames.
"""
import itertools
import logging

import pytest
from fastapi.testclient import TestClient

import api.main as main
import escalation
import ml_signals
import sessions
from _helpers import BASELINE, FRAME, encoding_at_distance, patch_encoder
from auth_jwt import issue_token

PHONE = "9333300031"

# These tests are about the face match; the occlusion step that follows a
# passed one is covered in test_join_occlusion.py.
pytestmark = pytest.mark.usefixtures("join_without_occlusion")

REFUSED = {"ok": False, "detail": "verification_failed", "message": "Couldn't verify, try again"}


def _assert_refused(body, caplog, reason):
    """The caller gets only the neutral refusal; the reason is in the
    server log."""
    assert body == REFUSED
    assert any(r.getMessage().endswith(f": {reason}") for r in caplog.records), \
        [r.getMessage() for r in caplog.records]


@pytest.fixture(autouse=True)
def enrolled_user():
    main.CALL_TOKENS.clear()
    fields = {"name": "Carol", "face_encoding": list(BASELINE)}
    if main.users_collection.find_one({"phone": PHONE}) is None:
        main.users_collection.insert_one({"phone": PHONE, **fields})
    else:
        main.users_collection.update_one({"phone": PHONE}, {"$set": fields})
    yield
    main.CALL_TOKENS.clear()


@pytest.fixture()
def client():
    return TestClient(main.app)


def _gaze_session():
    session_id, session = sessions.create_gaze_session(phone=PHONE, dot_count=2)
    for i in range(2):
        sessions.record_gaze_result(session, i, True)
    return session_id


def _join(client, frames, gaze_session_id=None):
    return client.post(
        "/call/join-verify",
        headers={"Authorization": f"Bearer {issue_token(PHONE, 'Carol')}"},
        json={"frames": frames, "gaze_session_id": gaze_session_id or _gaze_session()},
    )


def test_matching_face_gets_a_call_token_carrying_the_baseline(client, monkeypatch):
    patch_encoder(monkeypatch, encoding_at_distance(0.3))

    body = _join(client, [FRAME] * 3).json()

    assert body["ok"] is True
    assert main.CALL_TOKENS[body["call_token"]]["baseline"] == BASELINE


def test_no_frames_fails(client, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="deepshield")
    patch_encoder(monkeypatch)
    body = _join(client, []).json()
    _assert_refused(body, caplog, "no_frames")


def test_undecodable_frames_count_as_no_face(client, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="deepshield")
    patch_encoder(monkeypatch)
    body = _join(client, ["not-an-image"] * 3).json()
    _assert_refused(body, caplog, "no_face")


def test_no_face_in_any_frame_fails(client, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="deepshield")
    patch_encoder(monkeypatch, face_count=0)
    body = _join(client, [FRAME] * 3).json()
    _assert_refused(body, caplog, "no_face")


def test_a_second_face_in_frame_fails(client, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="deepshield")
    patch_encoder(monkeypatch, face_count=2)
    body = _join(client, [FRAME] * 3).json()
    _assert_refused(body, caplog, "multiple_faces")


def test_someone_else_fails(client, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="deepshield")
    # Beyond MISMATCH_DISTANCE: a different person.
    patch_encoder(monkeypatch, encoding_at_distance(0.75))
    body = _join(client, [FRAME] * 3).json()
    _assert_refused(body, caplog, "face_mismatch")
    assert main.CALL_TOKENS == {}


def test_a_doubtful_match_is_not_enough(client, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="deepshield")
    # Between MATCH_DISTANCE and MISMATCH_DISTANCE: never GOOD.
    patch_encoder(monkeypatch, encoding_at_distance(0.55))
    body = _join(client, [FRAME] * 3).json()
    _assert_refused(body, caplog, "face_mismatch")


def test_one_mismatching_frame_among_matches_fails(client, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="deepshield")
    seq = itertools.cycle([encoding_at_distance(0.2), encoding_at_distance(0.2),
                           encoding_at_distance(0.8)])
    patch_encoder(monkeypatch, lambda: next(seq))
    body = _join(client, [FRAME] * 3).json()
    _assert_refused(body, caplog, "face_mismatch")


def test_fewer_than_the_minimum_matching_frames_fails(client, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="deepshield")
    patch_encoder(monkeypatch, encoding_at_distance(0.2))
    frames = [FRAME] * (escalation.JOIN_MIN_MATCHING_FRAMES - 1)
    frames += ["not-an-image"] * 2
    body = _join(client, frames).json()
    _assert_refused(body, caplog, "face_mismatch")


def test_only_the_first_join_max_frames_are_examined(client, monkeypatch):
    calls = []

    def counting(frame_bgr):
        calls.append(1)
        return {"encoding": list(BASELINE), "face_count": 1, "elapsed_ms": 0.0}

    monkeypatch.setattr(ml_signals, "encode_face", counting)
    # The request may carry up to JOIN_VERIFY_MAX_FRAMES (> JOIN_MAX_FRAMES).
    assert main.JOIN_VERIFY_MAX_FRAMES > escalation.JOIN_MAX_FRAMES
    body = _join(client, [FRAME] * main.JOIN_VERIFY_MAX_FRAMES).json()

    assert body["ok"] is True
    assert len(calls) == escalation.JOIN_MAX_FRAMES


def test_gaze_gate_is_checked_before_any_face_work(client, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="deepshield")
    def boom(frame_bgr):
        raise AssertionError("encoder must not run when the gaze gate fails")

    monkeypatch.setattr(ml_signals, "encode_face", boom)
    response = client.post(
        "/call/join-verify",
        headers={"Authorization": f"Bearer {issue_token(PHONE, 'Carol')}"},
        json={"frames": [FRAME] * 3, "gaze_session_id": "does-not-exist"},
    )
    _assert_refused(response.json(), caplog, "gaze_check_failed")


def test_join_request_over_the_frame_cap_is_rejected(client):
    response = _join(client, [FRAME] * (main.JOIN_VERIFY_MAX_FRAMES + 1))
    assert response.status_code == 422
