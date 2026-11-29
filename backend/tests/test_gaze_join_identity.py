"""Join gaze steps are bound to the enrolled face, and retries are capped.

Driven through the real /enroll/gaze-challenge, /enroll/gaze-reveal,
/enroll/gaze-verify and /call/join-verify endpoints. Only the CV leaves are
stubbed: frame decoding, MediaPipe landmarks + face count, the gaze decision
and dlib's encoding. Each fake frame string names the person in it ("A",
"B", ...; "nobody" = no face, "crowd" = two faces), optionally with a "#n"
tag, so a test can put a different person in front of the camera for a
single frame or step and see which frames dlib was run on.
"""
from datetime import datetime, timezone
from itertools import count

import logging

import numpy as np
import pytest
from fastapi.testclient import TestClient

import api.main as main
import sessions
from api.face_utils import FaceEncodingError
from auth_jwt import issue_token


ENROLLED = [0.0] * 128
# Distances from ENROLLED: A 0.0; A_PLUS and A_MINUS 0.566 each (both pass
# on their own, under 0.6) but 1.13 from each other; B 1.13.
PEOPLE = {
    "A": [0.0] * 128,
    "A_PLUS": [0.05] * 128,
    "A_MINUS": [-0.05] * 128,
    "B": [0.1] * 128,
}
_PHONES = count(7300000001)


class _Users:
    def __init__(self):
        self.documents = {}

    def find_one(self, query):
        return self.documents.get(query.get("phone"))

    def update_one(self, query, update):
        document = self.find_one(query)
        if document is not None:
            document.update(update.get("$set", {}))


@pytest.fixture
def gaze_env(monkeypatch):
    users = _Users()
    monkeypatch.setattr(main, "users_collection", users)
    monkeypatch.setattr(main, "JOIN_FACE_MATCH_THRESHOLD", 0.6)
    monkeypatch.setattr(main.liveness_thresholds, "LIVENESS_TEST_MODE", False)

    def decode(data):
        # Carry the label through on the array object itself.
        frame = np.zeros((8, 8, 3), dtype=np.uint8).view(_LabelledFrame)
        frame.label = data
        frame.person = data.split("#")[0]
        return frame

    def encode(frame):
        dlib_calls.append(frame.label)
        person = frame.person
        if person in ("nobody", "dlib_miss"):
            raise FaceEncodingError("no_face_detected")
        if person == "crowd":
            raise FaceEncodingError("multiple_faces_detected")
        return PEOPLE[person]

    def landmarks_with_count(frame):
        faces = {"nobody": 0, "crowd": 2}.get(frame.person, 1)
        return ([object()] if faces else None), faces

    gaze_outcome = {"passed": True, "dlib_calls": []}
    dlib_calls = gaze_outcome["dlib_calls"]
    monkeypatch.setattr(main, "_decode_frame", decode)
    monkeypatch.setattr(main.ml_signals, "compute_encoding", encode)
    monkeypatch.setattr(
        main.cv_engine, "extract_landmarks_with_face_count", landmarks_with_count,
    )
    monkeypatch.setattr(
        main.cv_engine,
        "gaze_check_detail",
        lambda _landmarks, _x, _y: {
            "passed": gaze_outcome["passed"],
            "baseline": (0.0, 0.0),
            "dx": 0.12 if gaze_outcome["passed"] else 0.02,
            "dy": 0.01,
            "x_required": True,
            "y_required": False,
            "reason": "pass" if gaze_outcome["passed"] else "no_x_movement",
        },
    )
    main.CALL_TOKENS.clear()
    with TestClient(main.app) as client:
        yield _GazeDriver(client, users), gaze_outcome
    main.CALL_TOKENS.clear()


class _LabelledFrame(np.ndarray):
    label = None
    person = None


class _GazeDriver:
    def __init__(self, client, users):
        self.client = client
        self.users = users

    def enrolled_user(self):
        phone = str(next(_PHONES))
        now = datetime.now(timezone.utc)
        self.users.documents[phone] = {
            "phone": phone,
            "name": "Gaze User",
            "face_encoding": list(ENROLLED),
            "identity_verification": {
                "status": "verified",
                "checks_passed": 3,
                "checks_required": 3,
                "verified_at": now,
            },
            "enrollment_consent": {
                "version": main.ENROLLMENT_CONSENT_VERSION,
                "consented_at": now,
            },
        }
        return phone

    def headers(self, phone):
        return {"Authorization": f"Bearer {issue_token(phone)}"}

    def challenge(self, phone, dot_count=3):
        response = self.client.get(
            "/enroll/gaze-challenge",
            params={"dot_count": dot_count},
            headers=self.headers(phone),
        )
        assert response.status_code == 200
        return response.json()["session_id"]

    def reveal(self, phone, session_id, index):
        return self.client.get(
            "/enroll/gaze-reveal",
            params={"session_id": session_id, "index": index},
            headers=self.headers(phone),
        ).json()

    def verify(self, phone, session_id, index, person, frames=4):
        return self.client.post(
            "/enroll/gaze-verify",
            headers=self.headers(phone),
            json={
                "session_id": session_id,
                "index": index,
                "frames": [person] * frames if isinstance(person, str) else person,
                "timestamps": [],
            },
        ).json()

    def step(self, phone, session_id, index, person):
        revealed = self.reveal(phone, session_id, index)
        assert "error" not in revealed, revealed
        return self.verify(phone, session_id, index, person)

    def join(self, phone, session_id, person="A"):
        return self.client.post(
            "/call/join-verify",
            headers=self.headers(phone),
            json={"gaze_session_id": session_id, "frames": [person] * 3},
        ).json()


# ── same person passes ──────────────────────────────────────────────────────

def test_same_person_on_every_step_passes_join(gaze_env):
    driver, _ = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)

    for index in range(3):
        result = driver.step(phone, session_id, index, "A")
        assert result["ok"] is True, result
        assert result["attempt"] == 1

    joined = driver.join(phone, session_id)
    assert joined["ok"] is True, joined
    assert joined["call_token"] in main.CALL_TOKENS


def test_same_person_passes_after_one_gaze_retry(gaze_env):
    driver, gaze = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone, dot_count=2)

    gaze["passed"] = False
    missed = driver.step(phone, session_id, 0, "A")
    assert missed["ok"] is False
    assert missed["attempts_remaining"] == 1
    assert missed["session_dead"] is False

    gaze["passed"] = True
    assert driver.step(phone, session_id, 0, "A")["ok"] is True
    assert driver.step(phone, session_id, 1, "A")["ok"] is True
    assert driver.join(phone, session_id)["ok"] is True


# ── mixed people fail ───────────────────────────────────────────────────────

def test_one_step_by_another_person_fails_and_kills_the_session(gaze_env):
    """The live-run case: two steps by the enrolled user, one by someone else."""
    driver, _ = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)

    assert driver.step(phone, session_id, 0, "A")["ok"] is True
    assert driver.step(phone, session_id, 1, "A")["ok"] is True
    impostor = driver.step(phone, session_id, 2, "B")

    assert impostor["ok"] is False
    assert impostor["detail"] == "face_mismatch"
    assert impostor["session_dead"] is True
    # No second chance at that step, and the session cannot be joined with.
    assert driver.reveal(phone, session_id, 2)["error"] == "gaze_session_dead"
    joined = driver.join(phone, session_id)
    assert joined == {"ok": False, "detail": "gaze_check_failed"}
    assert main.CALL_TOKENS == {}


def test_impostor_step_fails_even_when_join_frames_are_the_enrolled_user(gaze_env):
    driver, _ = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)

    assert driver.step(phone, session_id, 0, "B")["detail"] == "face_mismatch"
    assert driver.join(phone, session_id, person="A")["ok"] is False


def test_a_step_that_mixes_two_people_fails(gaze_env):
    driver, _ = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)

    driver.reveal(phone, session_id, 0)
    # Of 4 single-face frames, dlib samples positions 0, 2 and 3.
    mixed = driver.verify(phone, session_id, 0, ["A", "A", "B", "A"])
    assert mixed["ok"] is False
    assert mixed["detail"] == "face_mismatch"
    assert mixed["session_dead"] is True


def test_steps_that_each_match_enrollment_but_not_each_other_fail(gaze_env):
    driver, _ = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)

    assert driver.step(phone, session_id, 0, "A_PLUS")["ok"] is True
    second = driver.step(phone, session_id, 1, "A_MINUS")

    assert second["ok"] is False
    assert second["detail"] == "face_inconsistent_across_steps"
    assert second["session_dead"] is True


def test_join_rechecks_step_to_step_distance(gaze_env):
    """Defense in depth: even if step encodings were recorded as passed,
    join-verify refuses steps that are not all the same face."""
    driver, _ = gaze_env
    phone = driver.enrolled_user()
    session_id, session = sessions.create_gaze_session(phone=phone, dot_count=2)
    sessions.reveal_gaze(session_id, 0)
    sessions.record_gaze_result(session, 0, True, step_encoding=PEOPLE["A_PLUS"])
    sessions.reveal_gaze(session_id, 1)
    sessions.record_gaze_result(session, 1, True, step_encoding=PEOPLE["A_MINUS"])

    assert driver.join(phone, session_id) == {
        "ok": False, "detail": "gaze_steps_different_faces",
    }


def test_join_refuses_steps_without_face_evidence(gaze_env):
    driver, _ = gaze_env
    phone = driver.enrolled_user()
    session_id, session = sessions.create_gaze_session(phone=phone, dot_count=2)
    for index in range(2):
        sessions.reveal_gaze(session_id, index)
        sessions.record_gaze_result(session, index, True)

    assert driver.join(phone, session_id) == {
        "ok": False, "detail": "gaze_identity_unverified",
    }


def test_join_frames_must_match_the_gaze_steps(gaze_env):
    driver, _ = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone, dot_count=2)
    assert driver.step(phone, session_id, 0, "A_PLUS")["ok"] is True
    assert driver.step(phone, session_id, 1, "A_PLUS")["ok"] is True

    joined = driver.join(phone, session_id, person="A_MINUS")
    assert joined == {"ok": False, "detail": "join_face_differs_from_gaze_steps"}


@pytest.mark.parametrize("person, detail", [
    ("nobody", "no_face_detected"),
    ("crowd", "multiple_faces_detected"),
])
def test_step_frames_need_exactly_one_face(gaze_env, person, detail):
    driver, _ = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)

    driver.reveal(phone, session_id, 0)
    result = driver.verify(phone, session_id, 0, ["A", person, "A"])
    assert result["ok"] is False
    assert result["detail"] == detail
    # Not fatal on its own: it costs one attempt.
    assert result["session_dead"] is False
    assert result["attempts_remaining"] == 1


# ── retry cap ───────────────────────────────────────────────────────────────

def test_two_failed_attempts_kill_the_session(gaze_env):
    driver, gaze = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)
    gaze["passed"] = False

    first = driver.step(phone, session_id, 0, "A")
    assert (first["attempt"], first["session_dead"]) == (1, False)
    second = driver.step(phone, session_id, 0, "A")
    assert (second["attempt"], second["session_dead"]) == (2, True)
    assert second["attempts_remaining"] == 0

    gaze["passed"] = True
    assert driver.reveal(phone, session_id, 0)["error"] == "gaze_session_dead"
    assert driver.verify(phone, session_id, 0, "A")["detail"] == "gaze_session_dead"
    assert sessions.SESSIONS[session_id]["dead_reason"] == "attempts_exhausted"


def test_third_reveal_of_a_failing_index_is_refused(gaze_env):
    """Reveal-only probing also counts: the old flow let one session reveal
    index 1 five times until it passed."""
    driver, _ = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)

    assert driver.reveal(phone, session_id, 0)["attempt"] == 1
    assert driver.reveal(phone, session_id, 0)["attempt"] == 2
    third = driver.reveal(phone, session_id, 0)
    assert third["error"] == "gaze_attempts_exhausted"
    assert driver.reveal(phone, session_id, 0)["error"] == "gaze_session_dead"


def test_one_reveal_allows_only_one_verify(gaze_env):
    driver, gaze = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)
    gaze["passed"] = False

    driver.reveal(phone, session_id, 0)
    assert driver.verify(phone, session_id, 0, "A")["ok"] is False
    gaze["passed"] = True
    replay = driver.verify(phone, session_id, 0, "A")
    assert replay["ok"] is False
    assert replay["detail"] == "not_revealed"


def test_new_challenge_after_a_dead_session_has_fresh_attempts(gaze_env):
    driver, gaze = gaze_env
    phone = driver.enrolled_user()
    dead = driver.challenge(phone, dot_count=2)
    gaze["passed"] = False
    driver.step(phone, dead, 0, "A")
    assert driver.step(phone, dead, 0, "A")["session_dead"] is True

    gaze["passed"] = True
    fresh = driver.challenge(phone, dot_count=2)
    assert fresh != dead
    assert driver.step(phone, fresh, 0, "A")["attempt"] == 1
    assert driver.step(phone, fresh, 1, "A")["ok"] is True
    assert driver.join(phone, fresh)["ok"] is True


def test_every_attempt_is_logged(gaze_env, caplog):
    driver, gaze = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone, dot_count=2)
    caplog.set_level(logging.INFO, logger="deepshield.gaze")

    gaze["passed"] = False
    driver.step(phone, session_id, 0, "A")
    gaze["passed"] = True
    driver.step(phone, session_id, 0, "A")
    driver.step(phone, session_id, 1, "B")

    attempts = [r.getMessage() for r in caplog.records if "GAZE_ATTEMPT" in r.getMessage()]
    reveals = [r.getMessage() for r in caplog.records if "GAZE_REVEAL" in r.getMessage()]
    assert len(attempts) == 3
    assert len(reveals) == 3
    assert "index=0 attempt=1/2 result=FAIL" in attempts[0]
    assert "dx=0.0200" in attempts[0]
    assert "index=0 attempt=2/2 result=PASS" in attempts[1]
    assert "identity=matched" in attempts[1]
    assert "index=1 attempt=1/2 result=FAIL detail=face_mismatch" in attempts[2]
    assert "dead_reason=face_mismatch" in attempts[2]
    assert phone not in " ".join(attempts + reveals)


# ── rule 1: test mode does not relax face matching ─────────────────────────

def test_test_mode_still_kills_a_session_with_another_persons_step(gaze_env, monkeypatch):
    driver, _ = gaze_env
    monkeypatch.setattr(main.liveness_thresholds, "LIVENESS_TEST_MODE", True)
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone, dot_count=2)

    assert driver.step(phone, session_id, 0, "A")["ok"] is True
    impostor = driver.step(phone, session_id, 1, "B")
    assert impostor["detail"] == "face_mismatch"
    assert impostor["session_dead"] is True
    assert driver.join(phone, session_id, person="A")["ok"] is False


def test_test_mode_still_enforces_the_join_identity_chain(gaze_env, monkeypatch):
    driver, _ = gaze_env
    monkeypatch.setattr(main.liveness_thresholds, "LIVENESS_TEST_MODE", True)
    phone = driver.enrolled_user()
    session_id, session = sessions.create_gaze_session(phone=phone, dot_count=2)
    sessions.reveal_gaze(session_id, 0)
    sessions.record_gaze_result(session, 0, True, step_encoding=PEOPLE["A_PLUS"])
    sessions.reveal_gaze(session_id, 1)
    sessions.record_gaze_result(session, 1, True, step_encoding=PEOPLE["A_MINUS"])

    assert driver.join(phone, session_id) == {
        "ok": False, "detail": "gaze_steps_different_faces",
    }


def test_test_mode_still_caps_retries(gaze_env, monkeypatch):
    driver, gaze = gaze_env
    monkeypatch.setattr(main.liveness_thresholds, "LIVENESS_TEST_MODE", True)
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)
    gaze["passed"] = False

    driver.step(phone, session_id, 0, "A")
    assert driver.step(phone, session_id, 0, "A")["session_dead"] is True


# ── rule 2: per-frame face rules ────────────────────────────────────────────

def test_a_mismatching_face_on_a_sampled_frame_kills_the_session(gaze_env):
    driver, _ = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)

    driver.reveal(phone, session_id, 0)
    # 10 single-face frames: dlib samples positions 0, 5 and 9.
    frames = ["A"] * 10
    frames[9] = "B"
    result = driver.verify(phone, session_id, 0, frames)
    assert (result["detail"], result["session_dead"]) == ("face_mismatch", True)


@pytest.mark.parametrize("no_face_frames, ok", [(1, True), (2, True), (3, False)])
def test_no_face_frames_are_tolerated_down_to_80_percent(gaze_env, no_face_frames, ok):
    """10 frames: 9 or 8 with one matching face (90%, 80%) pass; 7 (70%) fail
    the attempt without killing the session."""
    driver, _ = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)

    driver.reveal(phone, session_id, 0)
    frames = ["nobody"] * no_face_frames + ["A"] * (10 - no_face_frames)
    result = driver.verify(phone, session_id, 0, frames)
    assert result["ok"] is ok, result
    if not ok:
        assert result["detail"] == "no_face_detected"
        assert result["session_dead"] is False
        assert result["attempts_remaining"] == 1


def test_a_frame_with_several_faces_fails_the_attempt_but_not_the_session(gaze_env):
    driver, _ = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone, dot_count=2)

    driver.reveal(phone, session_id, 0)
    crowded = driver.verify(phone, session_id, 0, ["A"] * 9 + ["crowd"])
    assert crowded["detail"] == "multiple_faces_detected"
    assert crowded["session_dead"] is False

    # The retry on the same session can still pass and join.
    assert driver.step(phone, session_id, 0, "A")["ok"] is True
    assert driver.step(phone, session_id, 1, "A")["ok"] is True
    assert driver.join(phone, session_id)["ok"] is True


def test_a_sample_dlib_finds_no_face_in_fails_the_attempt(gaze_env):
    driver, _ = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)

    driver.reveal(phone, session_id, 0)
    # MediaPipe sees a face in every frame; dlib misses the middle sample.
    frames = [f"A#{i}" for i in range(10)]
    frames[5] = "dlib_miss#5"
    result = driver.verify(phone, session_id, 0, frames)
    assert (result["detail"], result["session_dead"]) == ("no_face_detected", False)


# ── rule 3: dlib on 3 evenly spaced frames per step, plus the join frames ───

def test_dlib_runs_on_three_evenly_spaced_single_face_frames_per_step(gaze_env):
    driver, gaze = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone, dot_count=2)

    driver.reveal(phone, session_id, 0)
    frames = [f"A#{i}" for i in range(11)]
    assert driver.verify(phone, session_id, 0, frames)["ok"] is True
    assert gaze["dlib_calls"] == ["A#0", "A#5", "A#10"]

    # No-face frames are skipped: samples come from single-face frames only.
    gaze["dlib_calls"].clear()
    driver.reveal(phone, session_id, 1)
    frames = ["nobody#0"] + [f"A#{i}" for i in range(1, 10)]
    assert driver.verify(phone, session_id, 1, frames)["ok"] is True
    assert gaze["dlib_calls"] == ["A#1", "A#5", "A#9"]

    # join-verify still encodes every join frame (3 here).
    gaze["dlib_calls"].clear()
    assert driver.join(phone, session_id)["ok"] is True
    assert len(gaze["dlib_calls"]) == 3


def test_evenly_spaced_positions():
    assert main._evenly_spaced(0, 3) == []
    assert main._evenly_spaced(2, 3) == [0, 1]
    assert main._evenly_spaced(4, 3) == [0, 2, 3]
    assert main._evenly_spaced(10, 3) == [0, 5, 9]
    assert main._evenly_spaced(11, 3) == [0, 5, 10]
