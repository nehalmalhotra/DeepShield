"""Enrollment steps encode faces like the gaze check: MediaPipe on every
frame, dlib (at MediaPipe's box, no detector) on 3 evenly spaced single-face
frames plus both sides of any face-box jump, on the face worker, never under
the session lock. Any sampled mismatch fails the step."""
import threading

import numpy as np
import pytest

import api.main as main
import cv_engine
import sessions
from tests.test_enrollment_commit import PHONE, _landmarks, _setup_enrollment, _verify

PEOPLE = {"A": [0.0] * 128, "A2": [0.01] * 128, "B": [0.1] * 128}
FRAME = 200


class _Frame(np.ndarray):
    label = ""


def _box_landmarks(shift=0.0, grow=0.0, yaw=0.0):
    """Commit-test landmarks (they drive the liveness features), moved or
    scaled to make a face-box jump, optionally with the head turned so
    landmarkUtils.getYaw reads `yaw` (cheeks 0.6 apart: nose x offset is
    -yaw * 0.6)."""
    points = _landmarks()
    if yaw:
        points[1] = cv_engine.Point(0.5 - yaw * 0.6, points[1].y, points[1].z)
    return [
        cv_engine.Point(0.5 + (p.x - 0.5) * (1 + grow) + shift,
                        0.5 + (p.y - 0.5) * (1 + grow), p.z)
        for p in points
    ]


@pytest.fixture
def step(monkeypatch):
    """A first-enrollment session (or re-enrollment with stored=...) whose
    frames are labels "PERSON[#n][@moved|@crowd]"."""
    state = {"dlib": [], "boxes": [], "threads": []}

    def make(stored=None, liveness=None, prompts=("blink_smile", "smile_nod")):
        document = {"phone": PHONE, "name": "Example"}
        if stored is not None:
            document["face_encoding"] = stored
        session_id, session, collection = _setup_enrollment(
            monkeypatch, document=document, liveness=liveness,
            prompts=list(prompts),
        )

        def decode(data):
            frame = np.zeros((FRAME, FRAME, 3), np.uint8).view(_Frame)
            frame.label = data.split(":")[-1]
            return frame

        def mediapipe(frame):
            if "@crowd" in frame.label:
                return _box_landmarks(), 2
            if frame.label.startswith("nobody"):
                return None, 0
            return _box_landmarks(
                shift=0.3 if "@moved" in frame.label else 0.0,
                yaw=-1.05 if "@turned" in frame.label else 0.0,
            ), 1

        def encode_at(frame, box):
            # dlib must run off the session lock, on the face worker.
            probe = []

            def try_lock():
                acquired = session["behavioral_lock"].acquire(timeout=0.5)
                if acquired:
                    session["behavioral_lock"].release()   # by its owner
                probe.append(acquired)

            thread = threading.Thread(target=try_lock)
            thread.start()
            thread.join()
            state["lock_free"] = state.get("lock_free", True) and probe[0]
            state["threads"].append(threading.current_thread().name)
            state["dlib"].append(frame.label)
            state["boxes"].append(box)
            return PEOPLE[frame.label.split("#")[0].split("@")[0]]

        monkeypatch.setattr(main, "_decode_frame", decode)
        monkeypatch.setattr(main.cv_engine, "extract_landmarks_with_face_count", mediapipe)
        monkeypatch.setattr(main.ml_signals, "compute_encoding_at", encode_at)
        state["session"] = session
        state["collection"] = collection
        return session_id

    yield make, state
    session = state.get("session")
    if session is not None:
        sessions.SESSIONS.pop(session["session_id"], None)


def _frames(*labels):
    return [f"frame:{label}" for label in labels]


def test_dlib_runs_on_three_evenly_spaced_frames_at_mediapipes_box(step):
    make, state = step
    session_id = make()
    result = _verify(session_id, 0, frame_data=_frames(*(f"A#{n}" for n in range(11))))

    assert result["ok"] is True, result
    assert state["dlib"] == ["A#0", "A#5", "A#10"]
    assert len(set(state["boxes"])) == 1
    top, right, bottom, left = state["boxes"][0]
    assert 0 <= left < right <= FRAME and 0 <= top < bottom <= FRAME


def test_frames_without_a_face_are_never_sampled(step):
    make, state = step
    session_id = make()
    labels = ["nobody#0"] + [f"A#{n}" for n in range(1, 10)]
    assert _verify(session_id, 0, frame_data=_frames(*labels))["ok"] is True
    assert state["dlib"] == ["A#1", "A#5", "A#9"]


def test_a_face_box_jump_forces_dlib_on_both_sides(step):
    make, state = step
    session_id = make()
    labels = [f"A#{n}" for n in range(11)]
    labels[3] = "A#3@moved"
    assert _verify(session_id, 0, frame_data=_frames(*labels))["ok"] is True
    assert state["dlib"] == ["A#0", "A#2", "A#3@moved", "A#4", "A#5", "A#10"]


def test_reenrollment_fails_if_any_sampled_frame_is_another_face(step):
    make, state = step
    session_id = make(stored=PEOPLE["A"])
    labels = [f"A#{n}" for n in range(11)]
    labels[5] = "B#5"          # a sampled position
    result = _verify(session_id, 0, frame_data=_frames(*labels))
    assert result["ok"] is False
    assert result["detail"] == "Face match failed"
    assert "B#5" in state["dlib"]


def test_a_swap_at_a_jump_is_caught_even_between_samples(step):
    make, state = step
    session_id = make(stored=PEOPLE["A"])
    labels = [f"A#{n}" for n in range(11)]
    labels[3] = "B#3@moved"    # not an evenly spaced sample; caught by the jump
    result = _verify(session_id, 0, frame_data=_frames(*labels))
    assert result["ok"] is False
    assert result["detail"] == "Face match failed"


def test_first_enrollment_fails_when_sampled_frames_disagree(step):
    make, state = step
    session_id = make()
    labels = [f"A#{n}" for n in range(11)]
    labels[10] = "B#10"
    result = _verify(session_id, 0, frame_data=_frames(*labels))
    assert result["ok"] is False
    assert state["session"]["identity_inconsistent"] is True


def test_a_frame_with_several_faces_fails_the_step(step):
    make, state = step
    session_id = make()
    labels = [f"A#{n}" for n in range(11)]
    labels[7] = "A#7@crowd"
    result = _verify(session_id, 0, frame_data=_frames(*labels))
    assert result["ok"] is False
    assert result["detail"] == "Face encoding failed: multiple_faces_detected"


def test_dlib_runs_on_the_face_worker_with_the_session_lock_free(step):
    make, state = step
    session_id = make()
    assert _verify(session_id, 0, frame_data=_frames("A#0", "A#1", "A#2"))["ok"] is True
    assert state["lock_free"] is True
    assert all(name.startswith("face-work") for name in state["threads"])


def test_enrollment_and_join_use_the_same_encoder():
    """The template enrollment stores and the encodings join compares come
    from one function: dlib at a known box."""
    import inspect

    source = inspect.getsource(main)
    assert "ml_signals.compute_encoding(" not in source
    assert source.count("ml_signals.compute_encoding_at(") >= 2


# ── frontal-only identity samples (live: nod_turn_left, yaw -1.05) ──────────
# "@turned" frames are the same person at yaw -1.05; dlib encodes them as
# "B" here, as far from the frontal template as they read live.

def test_an_extreme_yaw_frame_is_never_sampled_for_identity(step):
    make, state = step
    session_id = make(stored=PEOPLE["A"], prompts=("nod_turn_left", "blink_smile"))
    labels = [f"A#{n}" for n in range(13)]
    for n in (4, 5, 6, 7, 8):                  # the turn, with box jumps both ways
        labels[n] = f"B#{n}@turned@moved"
    result = _verify(session_id, 0, frame_data=_frames(*labels))

    assert result["ok"] is True, result
    assert not any("@turned" in label for label in state["dlib"])
    # The jumps are bracketed by the NEAREST frontal frame on each side.
    assert "A#3" in state["dlib"] and "A#9" in state["dlib"]
    assert state["session"]["dead_reason"] is None


def test_a_different_face_after_a_turn_is_still_caught(step):
    make, state = step
    session_id = make(stored=PEOPLE["A"], prompts=("nod_turn_left", "blink_smile"))
    labels = [f"A#{n}" for n in range(4)]
    labels += [f"B#{n}@turned@moved" for n in range(4, 7)]
    labels += [f"B#{n}" for n in range(7, 13)]          # someone else, frontal
    result = _verify(session_id, 0, frame_data=_frames(*labels))

    assert result["ok"] is False
    assert result["dead_reason"] == "face_mismatch"
    assert "B#7" in state["dlib"]


def test_a_step_with_no_frontal_frame_fails_without_ending_the_session(step):
    make, state = step
    session_id = make(stored=PEOPLE["A"], prompts=("nod_turn_left", "blink_smile"))
    result = _verify(session_id, 0, frame_data=_frames(*(f"A#{n}@turned" for n in range(6))))

    assert result["ok"] is False
    assert result["detail"] == "Face encoding failed: no_frontal_face"
    assert state["dlib"] == []
    assert state["session"]["dead_reason"] is None


def test_jump_forced_samples_are_capped_per_step(step):
    make, state = step
    session_id = make()
    labels = [f"A#{n}" for n in range(21)]
    for n in range(1, 21, 2):                    # a box jump at every other frame
        labels[n] = f"A#{n}@moved"
    assert _verify(session_id, 0, frame_data=_frames(*labels))["ok"] is True
    assert len(state["dlib"]) == main.IDENTITY_MAX_SAMPLES_PER_STEP == 6


# ── brief face loss during a head turn / nod ────────────────────────────────

def _with_face_loss(lost, total=15, after_person="A"):
    labels = [f"A#{n}" for n in range(total)]
    for n in range(5, 5 + lost):
        labels[n] = f"nobody#{n}"
    for n in range(5 + lost, total):
        labels[n] = f"{after_person}#{n}"
    return labels


def test_a_brief_face_loss_during_a_nod_is_excused_and_bracketed(step):
    make, state = step
    session_id = make(prompts=("smile_nod", "blink_smile"))
    # 4 lost frames at 140 ms: 700 ms from last face to face again; 11/15
    # single-face frames would fail the 80 % rule without the excuse.
    result = _verify(session_id, 0, frame_data=_frames(*_with_face_loss(4)))

    assert result["ok"] is True, result
    assert "A#4" in state["dlib"] and "A#9" in state["dlib"]


def test_the_same_face_loss_is_not_excused_for_other_actions(step):
    make, state = step
    session_id = make(prompts=("blink_smile", "smile_nod"))
    result = _verify(session_id, 0, frame_data=_frames(*_with_face_loss(4)))

    assert result["ok"] is False
    assert result["detail"] == "single_face_coverage_below_80_percent"


def test_a_face_loss_longer_than_a_second_is_not_excused(step):
    make, state = step
    session_id = make(prompts=("smile_nod", "blink_smile"))
    # 8 lost frames: 9 * 140 = 1260 ms > HEAD_MOVE_FACE_LOSS_MAX_MS.
    result = _verify(session_id, 0, frame_data=_frames(*_with_face_loss(8, total=19)))

    assert result["ok"] is False
    assert result["detail"] == "single_face_coverage_below_80_percent"


def test_identity_before_and_after_an_excused_loss_must_match(step):
    make, state = step
    session_id = make(prompts=("smile_nod", "blink_smile"))
    result = _verify(session_id, 0, frame_data=_frames(*_with_face_loss(4, after_person="B")))

    assert result["ok"] is False
    assert state["session"]["identity_inconsistent"] is True
    assert result["dead_reason"] == "face_mismatch"
