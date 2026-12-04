"""Join gaze steps are bound to the enrolled face, and retries are capped
(per 3-dot sequence: GAZE_JOIN_MAX_SEQUENCES, 2).

Driven through the real /enroll/gaze-challenge, /enroll/gaze-reveal,
/enroll/gaze-verify and /call/join-verify endpoints. Only the CV leaves are
stubbed: frame decoding, MediaPipe landmarks + face count, the gaze decision
and dlib's encoding at a known face box.

A fake frame is a label "PERSON[#n][@box]": PERSON is "A", "B", ... ("nobody"
= no face, "crowd" = two faces, "unencodable" = a face dlib cannot encode),
"#n" just tags the frame so a test can see which frames dlib ran on, and
"@box" moves the MediaPipe face box (see BOXES) to make continuity jumps.

Each step's dlib check runs in the background; `verify()` waits for it and
reports the session's dead_reason afterwards as result["final"].
"""
from datetime import datetime, timedelta, timezone
from itertools import count
import logging
import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

import api.main as main
import cv_engine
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
FRAME_SIZE = 200
# Normalized (left, top, right, bottom) face boxes; on a 200 px frame the
# default box is 80 px wide.
BOXES = {
    "": (0.30, 0.30, 0.70, 0.70),
    "nudged": (0.38, 0.30, 0.78, 0.70),    # centre +16 px = 20% of width
    "moved": (0.42, 0.30, 0.82, 0.70),     # centre +24 px = 30% of width
    "grown": (0.275, 0.275, 0.725, 0.725),  # area +26.6%
    "big": (0.25, 0.25, 0.75, 0.75),        # area +56%
    "turned": (0.30, 0.30, 0.70, 0.70),     # default box, head at yaw -1.05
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


class _LabelledFrame(np.ndarray):
    label = None
    person = None
    box = None


def _parse(label):
    rest, _, box = label.partition("@")
    return rest.split("#")[0], box


def _landmarks_for(box_name):
    left, top, right, bottom = BOXES[box_name]
    points = [cv_engine.Point(left, top, 0.0), cv_engine.Point(right, bottom, 0.0)]
    centre = cv_engine.Point((left + right) / 2, (top + bottom) / 2, 0.0)
    landmarks = points + [centre] * 476
    if box_name == "turned":
        # Cheeks 0.32 apart, nose shifted so landmarkUtils.getYaw = -1.05.
        landmarks[234] = cv_engine.Point(0.34, 0.5, 0.0)
        landmarks[454] = cv_engine.Point(0.66, 0.5, 0.0)
        landmarks[1] = cv_engine.Point(0.5 + 1.05 * 0.32, 0.5, 0.0)
    return landmarks


@pytest.fixture
def gaze_env(monkeypatch):
    users = _Users()
    monkeypatch.setattr(main, "users_collection", users)
    monkeypatch.setattr(main, "JOIN_FACE_MATCH_THRESHOLD", 0.6)
    monkeypatch.setattr(main.liveness_thresholds, "LIVENESS_TEST_MODE", False)
    state = {"passed": True, "dlib_calls": [], "dlib_gate": None}

    def decode(data):
        frame = np.zeros((FRAME_SIZE, FRAME_SIZE, 3), dtype=np.uint8).view(_LabelledFrame)
        frame.label = data
        frame.person, frame.box = _parse(data)
        return frame

    def landmarks_with_count(frame):
        faces = {"nobody": 0, "crowd": 2}.get(frame.person, 1)
        return (_landmarks_for(frame.box) if faces else None), faces

    def encode_at(frame, location):
        gate = state["dlib_gate"]
        if gate is not None:
            assert gate.wait(10), "test never released the dlib gate"
        state["dlib_calls"].append(frame.label)
        state.setdefault("locations", []).append(location)
        if frame.person == "unencodable":
            raise FaceEncodingError("face_encoding_generation_failed")
        return PEOPLE[frame.person]

    monkeypatch.setattr(main, "_decode_frame", decode)
    monkeypatch.setattr(
        main.cv_engine, "extract_landmarks_with_face_count", landmarks_with_count,
    )
    monkeypatch.setattr(main.ml_signals, "compute_encoding_at", encode_at)
    monkeypatch.setattr(
        main.cv_engine,
        "gaze_check_detail",
        lambda _landmarks, _x, _y, **_timing: {
            "passed": state["passed"],
            "baseline": (0.0, 0.0),
            "dx": 0.12 if state["passed"] else 0.02,
            "dy": 0.01,
            "x_required": True,
            "y_required": False,
            "reason": "pass" if state["passed"] else "no_x_movement",
            "x_threshold": main.cv_engine.GAZE_MOVEMENT_MIN_X,
            "y_threshold": main.cv_engine.GAZE_MOVEMENT_MIN_Y,
            "off_axis_tolerance": main.cv_engine.GAZE_OFF_AXIS_MAX_DRIFT,
            "axis_epsilon": main.cv_engine.GAZE_TARGET_AXIS_EPS,
        },
    )
    main.CALL_TOKENS.clear()
    with TestClient(main.app) as client:
        yield _GazeDriver(client, users), state
    if state["dlib_gate"] is not None:
        state["dlib_gate"].set()
    main.CALL_TOKENS.clear()


def timed_capture(session_id, index, frame_count, step_ms=20.0, baseline_frames=2):
    """(timestamps, target_shown_at) of a plausible client capture: it starts
    just after the server revealed this dot, the target appears after
    `baseline_frames` fixation frames, and it ends before "now"."""
    revealed = sessions.SESSIONS[session_id]["gaze_revealed_at"][index]
    start = (revealed if revealed is not None else time.time() * 1000) + 5.0
    timestamps = [start + step_ms * i for i in range(frame_count)]
    position = min(baseline_frames, max(frame_count - 1, 0))
    shown = timestamps[position] - step_ms / 2 if frame_count > 1 else timestamps[0]
    return timestamps, shown


class _GazeDriver:
    def __init__(self, client, users):
        self.client = client
        self.users = users

    def enrolled_user(self):
        phone = "+91" + str(next(_PHONES))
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

    def settle(self, session_id):
        session = sessions.SESSIONS[session_id]
        assert main._await_gaze_identity(session, timeout=10)
        return session.get("dead_reason")

    def verify(self, phone, session_id, index, person, frames=4, settle=True):
        frames = [person] * frames if isinstance(person, str) else person
        timestamps, shown = timed_capture(session_id, index, len(frames))
        result = self.client.post(
            "/enroll/gaze-verify",
            headers=self.headers(phone),
            json={
                "session_id": session_id,
                "index": index,
                "frames": frames,
                "timestamps": timestamps,
                "target_shown_at": shown,
            },
        ).json()
        if settle:
            result["final"] = self.settle(session_id)
        return result

    def step(self, phone, session_id, index, person, settle=True):
        revealed = self.reveal(phone, session_id, index)
        assert "error" not in revealed, revealed
        return self.verify(phone, session_id, index, person, settle=settle)

    def join(self, phone, session_id, person="A", frames=3):
        return self.client.post(
            "/call/join-verify",
            headers=self.headers(phone),
            json={
                "gaze_session_id": session_id,
                "frames": [person] * frames if isinstance(person, str) else person,
            },
        ).json()


# ── same person passes ──────────────────────────────────────────────────────

def test_same_person_on_every_step_passes_join(gaze_env):
    driver, _ = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)

    for index in range(3):
        result = driver.step(phone, session_id, index, "A")
        assert result["ok"] is True, result
        assert result["sequence"] == 1
        assert result["final"] is None

    joined = driver.join(phone, session_id)
    assert joined["ok"] is True, joined
    assert joined["call_token"] in main.CALL_TOKENS


def test_a_double_clicked_ready_costs_nothing_and_join_still_passes(gaze_env, caplog):
    driver, _ = gaze_env
    caplog.set_level(logging.INFO, logger="deepshield.gaze")
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)

    for index in range(3):
        first = driver.reveal(phone, session_id, index)
        repeat = driver.reveal(phone, session_id, index)
        assert (repeat["x"], repeat["y"], repeat["sequence"]) == (first["x"], first["y"], 1)
        result = driver.verify(phone, session_id, index, "A")
        assert (result["ok"], result["sequence"], result["sequences_remaining"]) == (True, 1, 2)
        # The duplicate verify a double click used to send is refused, and
        # neither kills the session nor changes the passed dot.
        late = driver.verify(phone, session_id, index, "A")
        assert late["ok"] is False
        assert late["final"] is None  # the session is still alive
        assert sessions.SESSIONS[session_id]["gaze_results"][index] is True

    assert driver.join(phone, session_id)["ok"] is True
    join_lines = [r.getMessage() for r in caplog.records if "JOIN_VERIFY" in r.getMessage()]
    assert "result=PASS" in join_lines[-1]
    assert "max_enrolled_distance=0.0000" in join_lines[-1]
    assert "threshold=0.60" in join_lines[-1]
    assert "template_encoder=mediapipe_box" in join_lines[-1]


def test_identity_logs_say_when_the_template_predates_the_mediapipe_encoder(
    gaze_env, caplog,
):
    driver, _ = gaze_env
    caplog.set_level(logging.INFO, logger="deepshield.gaze")
    phone = driver.enrolled_user()
    driver.users.documents[phone]["identity_verification"]["verified_at"] = (
        main.MEDIAPIPE_BOX_ENCODER_SINCE - timedelta(days=1)
    )
    session_id = driver.challenge(phone, dot_count=2)
    driver.step(phone, session_id, 0, "A")

    identity = [r.getMessage() for r in caplog.records if "GAZE_IDENTITY" in r.getMessage()]
    assert "template_encoder=predates_mediapipe_box" in identity[-1]
    assert "max_enrolled_distance=0.0000" in identity[-1]

    # A development partial enrollment has no verification date.
    driver.users.documents[phone]["identity_verification"]["verified_at"] = None
    driver.step(phone, session_id, 1, "A")
    identity = [r.getMessage() for r in caplog.records if "GAZE_IDENTITY" in r.getMessage()]
    assert "template_encoder=unknown template_verified_at=-" in identity[-1]


def test_same_person_passes_after_one_gaze_retry(gaze_env):
    driver, gaze = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)

    assert driver.step(phone, session_id, 0, "A")["ok"] is True
    gaze["passed"] = False
    missed = driver.step(phone, session_id, 1, "A")
    assert missed["ok"] is False
    # The miss ends sequence 1; the retry is a fresh sequence from dot 0.
    assert (missed["sequence"], missed["sequence_failed"], missed["next_index"]) == (1, True, 0)
    assert missed["sequences_remaining"] == 1
    assert missed["session_dead"] is False

    gaze["passed"] = True
    for index in range(3):
        result = driver.step(phone, session_id, index, "A")
        assert (result["ok"], result["sequence"]) == (True, 2)
    assert driver.join(phone, session_id)["ok"] is True


# ── mixed people fail ───────────────────────────────────────────────────────

def test_one_step_by_another_person_kills_the_session(gaze_env):
    """The live-run case: two steps by the enrolled user, one by someone else."""
    driver, _ = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)

    assert driver.step(phone, session_id, 0, "A")["ok"] is True
    assert driver.step(phone, session_id, 1, "A")["ok"] is True
    impostor = driver.step(phone, session_id, 2, "B")

    # The gaze itself tracked; the background face check then kills it.
    assert impostor["identity_pending"] is True
    assert impostor["final"] == "face_mismatch"
    assert driver.reveal(phone, session_id, 2)["error"] == "gaze_session_dead"
    assert driver.join(phone, session_id) == {"ok": False, "detail": "face_mismatch"}
    assert main.CALL_TOKENS == {}


def test_impostor_step_fails_even_when_join_frames_are_the_enrolled_user(gaze_env):
    driver, _ = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)

    assert driver.step(phone, session_id, 0, "B")["final"] == "face_mismatch"
    assert driver.join(phone, session_id, person="A")["ok"] is False


def test_an_impostor_on_a_missed_dot_still_kills_the_session(gaze_env):
    driver, gaze = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)
    gaze["passed"] = False

    missed = driver.step(phone, session_id, 0, "B")
    assert missed["ok"] is False
    assert missed["final"] == "face_mismatch"


def test_a_step_that_mixes_two_people_fails(gaze_env):
    driver, _ = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)

    driver.reveal(phone, session_id, 0)
    # Of 4 single-face frames, dlib samples positions 0, 2 and 3.
    mixed = driver.verify(phone, session_id, 0, ["A", "A", "B", "A"])
    assert mixed["final"] == "face_mismatch"


def test_steps_that_each_match_enrollment_but_not_each_other_fail(gaze_env):
    driver, _ = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)

    assert driver.step(phone, session_id, 0, "A_PLUS")["final"] is None
    second = driver.step(phone, session_id, 1, "A_MINUS")
    assert second["final"] == "face_inconsistent_across_steps"
    assert driver.join(phone, session_id) == {
        "ok": False, "detail": "face_inconsistent_across_steps",
    }


def test_step_consistency_is_checked_whichever_step_finishes_first(gaze_env):
    """Both steps run in the background; the later finisher compares itself
    with the earlier one, so the order they complete in does not matter."""
    driver, gaze = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)
    gaze["dlib_gate"] = threading.Event()

    assert driver.step(phone, session_id, 0, "A_PLUS", settle=False)["ok"] is True
    assert driver.step(phone, session_id, 1, "A_MINUS", settle=False)["ok"] is True
    gaze["dlib_gate"].set()
    assert driver.settle(session_id) == "face_inconsistent_across_steps"


def test_join_rechecks_step_to_step_distance(gaze_env):
    """Defense in depth: even if step encodings were recorded as passed,
    join-verify refuses steps that are not all the same face."""
    driver, _ = gaze_env
    phone = driver.enrolled_user()
    session_id, session = sessions.create_gaze_session(phone=phone, dot_count=3)
    sessions.reveal_gaze(session_id, 0)
    sessions.record_gaze_result(session, 0, True, step_encoding=PEOPLE["A_PLUS"])
    sessions.reveal_gaze(session_id, 1)
    sessions.record_gaze_result(session, 1, True, step_encoding=PEOPLE["A_MINUS"])
    sessions.reveal_gaze(session_id, 2)
    sessions.record_gaze_result(session, 2, True, step_encoding=PEOPLE["A_PLUS"])

    assert driver.join(phone, session_id) == {
        "ok": False, "detail": "gaze_steps_different_faces",
    }


def test_join_refuses_steps_without_face_evidence(gaze_env):
    driver, _ = gaze_env
    phone = driver.enrolled_user()
    session_id, session = sessions.create_gaze_session(phone=phone, dot_count=3)
    for index in range(3):
        sessions.reveal_gaze(session_id, index)
        sessions.record_gaze_result(session, index, True)

    assert driver.join(phone, session_id) == {
        "ok": False, "detail": "gaze_identity_unverified",
    }


def test_join_frames_must_match_the_gaze_steps(gaze_env):
    driver, _ = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)
    for index in range(3):
        assert driver.step(phone, session_id, index, "A_PLUS")["ok"] is True

    joined = driver.join(phone, session_id, person="A_MINUS")
    assert joined == {"ok": False, "detail": "join_face_differs_from_gaze_steps"}


@pytest.mark.parametrize("people, detail", [
    # Same rule as a gaze step: at least 80 % of the frames show one face.
    (["A", "nobody", "nobody", "A", "A"], "no_face_detected"),
    # A second face in any frame always fails.
    (["A", "crowd", "A", "A", "A"], "multiple_faces_detected"),
])
def test_join_frames_follow_the_gaze_step_face_rules(gaze_env, people, detail):
    driver, _ = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)
    for index in range(3):
        driver.step(phone, session_id, index, "A")

    joined = driver.join(phone, session_id, person=people)
    assert joined == {"ok": False, "detail": detail}


def test_one_faceless_join_frame_is_skipped_not_fatal(gaze_env):
    driver, _ = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)
    for index in range(3):
        driver.step(phone, session_id, index, "A")

    joined = driver.join(phone, session_id, person=["A", "nobody", "A", "A", "A"])
    assert joined["ok"] is True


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
    # Not fatal on its own: it ends this sequence, one is left.
    assert result["session_dead"] is False
    assert result["final"] is None
    assert (result["sequence_failed"], result["sequences_remaining"]) == (True, 1)


# ── join retry cap: 2 sequences ────────────────────────────────────────────

def test_two_failed_sequences_kill_the_session(gaze_env):
    driver, gaze = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)

    # Sequence 1 fails on its last dot, sequence 2 on its first.
    assert driver.step(phone, session_id, 0, "A")["ok"] is True
    assert driver.step(phone, session_id, 1, "A")["ok"] is True
    gaze["passed"] = False
    first = driver.step(phone, session_id, 2, "A")
    assert (first["sequence"], first["sequence_failed"], first["session_dead"]) == (1, True, False)
    assert (first["sequences_remaining"], first["next_index"]) == (1, 0)
    assert driver.reveal(phone, session_id, 2)["error"] == "challenge_order_required"

    second = driver.step(phone, session_id, 0, "A")
    assert (second["sequence"], second["session_dead"]) == (2, True)
    assert second["sequences_remaining"] == 0
    assert second["dead_reason"] == "attempts_exhausted"
    assert "next_index" not in second

    gaze["passed"] = True
    assert driver.reveal(phone, session_id, 0)["error"] == "gaze_session_dead"
    assert driver.verify(phone, session_id, 0, "A")["detail"] == "gaze_session_dead"
    assert sessions.SESSIONS[session_id]["dead_reason"] == "attempts_exhausted"
    assert driver.join(phone, session_id)["ok"] is False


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


def test_new_challenge_after_a_dead_session_has_fresh_sequences(gaze_env):
    driver, gaze = gaze_env
    phone = driver.enrolled_user()
    dead = driver.challenge(phone)
    gaze["passed"] = False
    assert driver.step(phone, dead, 0, "A")["session_dead"] is False
    assert driver.step(phone, dead, 0, "A")["session_dead"] is True

    gaze["passed"] = True
    fresh = driver.challenge(phone)
    assert fresh != dead
    assert driver.step(phone, fresh, 0, "A")["sequence"] == 1
    assert driver.step(phone, fresh, 1, "A")["ok"] is True
    assert driver.step(phone, fresh, 2, "A")["ok"] is True
    assert driver.join(phone, fresh)["ok"] is True


def test_every_attempt_and_identity_check_is_logged(gaze_env, caplog):
    driver, gaze = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone, dot_count=2)
    caplog.set_level(logging.INFO, logger="deepshield.gaze")

    gaze["passed"] = False
    driver.step(phone, session_id, 0, "A")
    gaze["passed"] = True
    driver.step(phone, session_id, 0, "A")
    driver.step(phone, session_id, 1, "B")

    messages = [r.getMessage() for r in caplog.records]
    attempts = [m for m in messages if "GAZE_ATTEMPT" in m]
    reveals = [m for m in messages if "GAZE_REVEAL" in m]
    identities = [m for m in messages if "GAZE_IDENTITY" in m]
    sequences = [m for m in messages if "GAZE_SEQUENCE" in m]
    assert len(attempts) == len(reveals) == len(identities) == 3
    assert "index=0 sequence=1/2 dot_try=1 result=FAIL" in attempts[0]
    assert "sequence_result=FAILED_RESTARTED next_sequence=2/2" in attempts[0]
    assert sequences == [
        "GAZE_SEQUENCE session=%s sequence=1/2 result=FAILED reason=no_x_movement "
        "next=RESTARTED dead_reason=-" % session_id[:8]
    ]
    assert "dx=0.0200" in attempts[0]
    assert "index=0 sequence=2/2 dot_try=1 result=PASS" in attempts[1]
    assert "sequence_result=CONTINUES" in attempts[1]
    assert "identity=pending" in attempts[1]
    assert "index=0 sequence=1/2 attempt_passed=False" in identities[0]
    assert "index=0 sequence=2/2 attempt_passed=True status=matched" in identities[1]
    assert "index=1 sequence=2/2 attempt_passed=True status=face_mismatch" in identities[2]
    assert "index=0 sequence=2/2 dot_try=1 target=" in reveals[1]
    assert "judged_direction=" in reveals[0]
    assert "x_min=0.0400 y_min=0.0300" in attempts[0]
    assert "off_axis_max=0.3500 axis_eps=0.5000" in attempts[0]
    assert "vertical_mode=off" in attempts[0] and "min_reaction_ms=120" in attempts[0]
    assert "max_reaction_ms=1000" in attempts[0]
    revealed = reveals[0].split("target=")[1].split()[0]
    assert f"target={revealed} " in attempts[0]
    assert "baseline_frames=3 min_frames=3" in attempts[0]
    assert "eye_openness_min=N/A" in attempts[0] and "closed_eye_ratio=0.1400" in attempts[0]
    assert "dead_reason=face_mismatch" in identities[2]
    assert phone not in " ".join(messages)


# ── face matching is never relaxed by test mode ─────────────────────────────

def test_test_mode_still_kills_a_session_with_another_persons_step(gaze_env, monkeypatch):
    driver, _ = gaze_env
    monkeypatch.setattr(main.liveness_thresholds, "LIVENESS_TEST_MODE", True)
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone, dot_count=2)

    assert driver.step(phone, session_id, 0, "A")["final"] is None
    assert driver.step(phone, session_id, 1, "B")["final"] == "face_mismatch"
    assert driver.join(phone, session_id, person="A")["ok"] is False


def test_test_mode_still_enforces_the_join_identity_chain(gaze_env, monkeypatch):
    driver, _ = gaze_env
    monkeypatch.setattr(main.liveness_thresholds, "LIVENESS_TEST_MODE", True)
    phone = driver.enrolled_user()
    session_id, session = sessions.create_gaze_session(phone=phone, dot_count=3)
    sessions.reveal_gaze(session_id, 0)
    sessions.record_gaze_result(session, 0, True, step_encoding=PEOPLE["A_PLUS"])
    sessions.reveal_gaze(session_id, 1)
    sessions.record_gaze_result(session, 1, True, step_encoding=PEOPLE["A_MINUS"])
    sessions.reveal_gaze(session_id, 2)
    sessions.record_gaze_result(session, 2, True, step_encoding=PEOPLE["A_PLUS"])

    assert driver.join(phone, session_id) == {
        "ok": False, "detail": "gaze_steps_different_faces",
    }


def test_test_mode_still_caps_join_retries_at_two_sequences(gaze_env, monkeypatch):
    driver, gaze = gaze_env
    monkeypatch.setattr(main.liveness_thresholds, "LIVENESS_TEST_MODE", True)
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)
    gaze["passed"] = False

    assert driver.step(phone, session_id, 0, "A")["session_dead"] is False
    assert driver.step(phone, session_id, 0, "A")["session_dead"] is True


# ── per-frame face rules ────────────────────────────────────────────────────

def test_a_mismatching_face_on_a_sampled_frame_kills_the_session(gaze_env):
    driver, _ = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)

    driver.reveal(phone, session_id, 0)
    # 10 single-face frames: dlib samples positions 0, 5 and 9.
    frames = ["A"] * 10
    frames[9] = "B"
    assert driver.verify(phone, session_id, 0, frames)["final"] == "face_mismatch"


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
    assert result["final"] is None
    if not ok:
        assert result["detail"] == "no_face_detected"
        assert result["session_dead"] is False
        assert result["sequences_remaining"] == 1


def test_a_frame_with_several_faces_fails_the_attempt_but_not_the_session(gaze_env):
    driver, _ = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)

    driver.reveal(phone, session_id, 0)
    crowded = driver.verify(phone, session_id, 0, ["A"] * 9 + ["crowd"])
    assert crowded["detail"] == "multiple_faces_detected"
    assert crowded["session_dead"] is False
    assert crowded["final"] is None

    # The retry (the next sequence) on the same session can still pass and join.
    for index in range(3):
        assert driver.step(phone, session_id, index, "A")["ok"] is True
    assert driver.join(phone, session_id)["ok"] is True


def test_a_passed_step_dlib_cannot_encode_kills_the_session(gaze_env):
    """MediaPipe saw one face but dlib could not encode a sample: the step can
    never carry face evidence, so the session ends."""
    driver, _ = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)

    driver.reveal(phone, session_id, 0)
    frames = [f"A#{i}" for i in range(10)]
    frames[5] = "unencodable#5"
    result = driver.verify(phone, session_id, 0, frames)
    assert result["ok"] is True
    assert result["final"] == "gaze_identity_unverified"
    assert driver.join(phone, session_id)["detail"] == "gaze_identity_unverified"


# ── dlib sampling, known face boxes, background checks ──────────────────────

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


def test_join_encodes_three_evenly_spaced_of_five_frames(gaze_env):
    driver, gaze = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)
    for index in range(3):
        driver.step(phone, session_id, index, "A")

    gaze["dlib_calls"].clear()
    joined = driver.join(phone, session_id, person=[f"A#{i}" for i in range(5)])
    assert joined["ok"] is True
    assert gaze["dlib_calls"] == ["A#0", "A#2", "A#4"]


def test_dlib_gets_mediapipes_face_box_in_dlib_order(gaze_env):
    driver, gaze = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone, dot_count=2)
    driver.step(phone, session_id, 0, "A")

    # BOXES[""] on a 200 px frame, as (top, right, bottom, left).
    assert set(gaze["locations"]) == {(60, 140, 140, 60)}


def test_a_step_returns_before_its_face_check_and_join_waits_for_it(gaze_env):
    driver, gaze = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)
    gate = gaze["dlib_gate"] = threading.Event()

    first = driver.step(phone, session_id, 0, "A", settle=False)
    assert first["ok"] is True and first["identity_pending"] is True
    assert gaze["dlib_calls"] == []          # dlib has not run yet
    # The next dots can be revealed and verified meanwhile.
    assert driver.step(phone, session_id, 1, "A", settle=False)["ok"] is True
    assert driver.step(phone, session_id, 2, "A", settle=False)["ok"] is True

    result = {}
    joiner = threading.Thread(target=lambda: result.update(driver.join(phone, session_id)))
    joiner.start()
    joiner.join(0.3)
    assert joiner.is_alive(), "join-verify must wait for the pending face checks"
    gate.set()
    joiner.join(10)
    assert result["ok"] is True, result


def test_a_mismatch_found_in_the_background_blocks_the_next_dot_and_the_join(gaze_env):
    driver, gaze = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)
    gate = gaze["dlib_gate"] = threading.Event()

    assert driver.step(phone, session_id, 0, "B", settle=False)["ok"] is True
    gate.set()
    assert driver.settle(session_id) == "face_mismatch"
    revealed = driver.reveal(phone, session_id, 1)
    assert (revealed["error"], revealed["dead_reason"]) == ("gaze_session_dead", "face_mismatch")
    assert driver.join(phone, session_id)["detail"] == "face_mismatch"


# ── continuity: face-box jumps force dlib on both sides ─────────────────────

def test_a_face_box_jump_forces_dlib_on_both_sides(gaze_env):
    driver, gaze = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)

    driver.reveal(phone, session_id, 0)
    frames = [f"A#{i}" for i in range(11)]
    frames[3] = "A#3@moved"   # jumps 2 -> 3 and back 3 -> 4
    assert driver.verify(phone, session_id, 0, frames)["final"] is None
    assert gaze["dlib_calls"] == ["A#0", "A#2", "A#3@moved", "A#4", "A#5", "A#10"]


def test_a_swap_hidden_between_samples_is_caught_at_the_jump(gaze_env):
    """B appears only in frame 3, never an evenly spaced sample (0, 5, 10),
    but the box jump around it sends that frame to dlib."""
    driver, _ = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)

    driver.reveal(phone, session_id, 0)
    frames = ["A"] * 11
    frames[3] = "B@big"
    assert driver.verify(phone, session_id, 0, frames)["final"] == "face_mismatch"


def test_small_face_box_changes_are_not_jumps(gaze_env):
    driver, gaze = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)

    driver.reveal(phone, session_id, 0)
    frames = [f"A#{i}" for i in range(11)]
    frames[3] = "A#3@nudged"
    frames[7] = "A#7@grown"
    assert driver.verify(phone, session_id, 0, frames)["ok"] is True
    assert gaze["dlib_calls"] == ["A#0", "A#5", "A#10"]


def test_evenly_spaced_positions():
    assert main._evenly_spaced(0, 3) == []
    assert main._evenly_spaced(2, 3) == [0, 1]
    assert main._evenly_spaced(4, 3) == [0, 2, 3]
    assert main._evenly_spaced(5, 3) == [0, 2, 4]
    assert main._evenly_spaced(10, 3) == [0, 5, 9]
    assert main._evenly_spaced(11, 3) == [0, 5, 10]


# ── frontal-only identity samples for gaze and join ─────────────────────────

def test_gaze_step_never_samples_an_extreme_yaw_frame(gaze_env):
    driver, state = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone, dot_count=2)
    # Turned frames would encode as B; they must never reach dlib.
    frames = ["A#0", "A#1", "B#2@turned", "B#3@turned", "A#4", "A#5"]
    driver.reveal(phone, session_id, 0)
    result = driver.verify(phone, session_id, 0, frames)

    assert result["ok"] is True, result
    assert result["final"] is None
    assert state["dlib_calls"] and not any("turned" in c for c in state["dlib_calls"])


def test_a_gaze_step_with_no_frontal_frame_is_a_retryable_miss(gaze_env):
    driver, state = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone, dot_count=2)
    driver.reveal(phone, session_id, 0)
    result = driver.verify(phone, session_id, 0, ["A@turned"] * 4)

    assert (result["ok"], result["detail"]) == (False, "no_frontal_face")
    assert result["final"] is None and result["sequences_remaining"] == 1
    assert state["dlib_calls"] == []


def test_join_frames_are_sampled_frontal_only(gaze_env):
    driver, state = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone)
    for index in range(3):
        assert driver.step(phone, session_id, index, "A")["ok"] is True
    state["dlib_calls"].clear()

    joined = driver.join(phone, session_id, ["A#0", "B#1@turned", "A#2", "A#3"], frames=4)
    assert joined["ok"] is True, joined
    assert not any("turned" in call for call in state["dlib_calls"])
