"""Enrollment steps encode faces like the gaze check: MediaPipe on every
frame, dlib (at MediaPipe's box, no detector) on the face worker, never under
the session lock. Only identity-quality frames are encoded (near-frontal,
still, eyes open, mouth closed): 3 evenly spaced, plus the nearest such frame
on a side of a jump or face loss that has none. A step is judged by the
median of its samples' distances; the same face must be on both sides of a
jump or face loss; fewer than 2 identity frames skip the face check."""
import threading

import numpy as np
import pytest

import api.main as main
import cv_engine
import sessions
from tests.test_enrollment_commit import PHONE, _landmarks, _setup_enrollment, _verify

# "Afar": the same person as A, encoded from a turned / mid-motion /
# mouth-open frame, which dlib places far from A's frontal template (live
# session 7577519e: 0.68-0.82). 0.08 * sqrt(128) = 0.905 from A.
PEOPLE = {"A": [0.0] * 128, "A2": [0.01] * 128, "B": [0.1] * 128, "Afar": [0.08] * 128}
FRAME = 200


class _Frame(np.ndarray):
    label = ""


def _box_landmarks(shift=0.0, grow=0.0, yaw=0.0, mouth=False, blink=False):
    """Commit-test landmarks (they drive the liveness features), moved or
    scaled to make a face-box jump, optionally with the head turned so
    landmarkUtils.getYaw reads `yaw` (cheeks 0.6 apart: nose x offset is
    -yaw * 0.6), the mouth open or the eyes closed."""
    points = _landmarks(eye_opening=0.005 if blink else 0.04)
    if mouth:
        points[14] = cv_engine.Point(points[14].x, points[13].y + 0.08, points[14].z)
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
                mouth="@mouth" in frame.label,
                blink="@blink" in frame.label,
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


def test_frames_around_a_face_box_jump_are_never_sampled(step):
    """A jump is movement: the jump frame and its neighbours are not
    identity frames. Still frames on both sides are sampled instead."""
    make, state = step
    session_id = make()
    labels = [f"A#{n}" for n in range(11)]
    labels[3] = "A#3@moved"
    assert _verify(session_id, 0, frame_data=_frames(*labels))["ok"] is True
    assert not {"A#2", "A#3@moved", "A#4"} & set(state["dlib"])
    positions = [int(label.split("#")[1].split("@")[0]) for label in state["dlib"]]
    assert any(p < 2 for p in positions) and any(p > 4 for p in positions)


def test_one_odd_sample_no_longer_fails_the_step_but_most_do(step, caplog):
    make, state = step
    session_id = make(stored=PEOPLE["A"])
    labels = [f"A#{n}" for n in range(11)]
    labels[5] = "B#5"          # one of the three samples
    result = _verify(session_id, 0, frame_data=_frames(*labels))
    assert result["ok"] is True, result                 # median of 0, 1.13, 0
    assert "B#5" in state["dlib"]
    line = next(r.getMessage() for r in caplog.records if "ENROLL_FACE_MATCH" in r.getMessage())
    assert "worst_sample=5 " in line + " " and "template_median=0.0000" in line
    # The odd sample is not part of the staged face either.
    assert state["session"]["candidate_encodings"][0] == pytest.approx(PEOPLE["A"])

    labels = [f"A#{n}" for n in range(11)]
    for n in (5, 10):
        labels[n] = f"B#{n}"
    retried = _verify(session_id, 1, frame_data=_frames(*labels))     # the last step
    assert (retried["ok"], retried["face_match"]) == (False, False)


def test_a_swap_across_a_jump_is_caught(step):
    make, state = step
    session_id = make()
    labels = [f"A#{n}" for n in range(5)] + ["B#5@moved"] + [f"B#{n}" for n in range(6, 11)]
    result = _verify(session_id, 0, frame_data=_frames(*labels))
    assert result["ok"] is False
    assert result["face_match"] is False


def test_a_step_whose_face_differs_from_the_heartbeat_references_fails(step):
    make, state = step
    session_id = make()
    state["session"]["monitor_encodings"] = [PEOPLE["A"], PEOPLE["A2"]]
    result = _verify(session_id, 0, frame_data=_frames(*(f"B#{n}" for n in range(11))))
    assert result["ok"] is False
    assert result["face_match"] is False
    assert state["session"]["consecutive_face_mismatches"] == 1
    assert state["session"]["dead_reason"] is None


def test_a_matched_step_resets_the_mismatch_count(step):
    make, state = step
    session_id = make(stored=PEOPLE["A"])
    missed = _verify(session_id, 0, frame_data=_frames(*(f"B#{n}" for n in range(11))))
    assert missed["face_match"] is False
    assert state["session"]["consecutive_face_mismatches"] == 1

    retried = _verify(
        session_id, 0, attempt_number=2,
        frame_data=_frames(*(f"A#{n}" for n in range(11))),
    )
    assert retried["ok"] is True, retried
    assert state["session"]["consecutive_face_mismatches"] == 0
    assert state["session"]["dead_reason"] is None


def test_each_face_match_distance_is_logged(step, caplog):
    make, state = step
    session_id = make(stored=PEOPLE["A"])
    _verify(session_id, 0, frame_data=_frames(*(f"B#{n}" for n in range(11))))
    lines = [r.getMessage() for r in caplog.records if "ENROLL_FACE_MATCH" in r.getMessage()]
    assert len(lines) == 1
    assert "result=mismatch" in lines[0]
    assert "distance=1.1314" in lines[0]           # |B - A| = 0.1 * sqrt(128)
    assert "consecutive_mismatches=1/3" in lines[0]
    # Every sample: position:distance/yaw/pitch/motion, and the worst one.
    assert "samples=0:1.1314/y" in lines[0] and "/m0.000" in lines[0]
    assert "worst_sample=" in lines[0] and "qualifying_frames=11" in lines[0]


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
    # Three evenly spaced identity frames (the turn's frames 4-8 and their
    # neighbours are not identity frames): before and after the turn.
    assert state["dlib"] == ["A#0", "A#10", "A#12"]
    assert state["session"]["dead_reason"] is None


def test_a_different_face_after_a_turn_is_still_caught(step):
    make, state = step
    session_id = make(stored=PEOPLE["A"], prompts=("nod_turn_left", "blink_smile"))
    labels = [f"A#{n}" for n in range(4)]
    labels += [f"B#{n}@turned@moved" for n in range(4, 7)]
    labels += [f"B#{n}" for n in range(7, 13)]          # someone else, frontal
    result = _verify(session_id, 0, frame_data=_frames(*labels))

    assert result["ok"] is False
    assert result["detail"] == "Face match failed"
    assert result["dead_reason"] is None       # one mismatch fails the step only
    assert state["dlib"] == ["A#0", "B#9", "B#12"]


def test_too_few_identity_frames_skip_the_face_check_without_a_strike(step, caplog):
    """No frame good enough to check identity: no mismatch is counted. With
    two steps both must carry face evidence, so this one fails (retryable)."""
    make, state = step
    session_id = make(stored=PEOPLE["A"], prompts=("nod_turn_left", "blink_smile"))
    result = _verify(session_id, 0, frame_data=_frames(*(f"A#{n}@turned" for n in range(6))))

    assert result["ok"] is False
    assert result["detail"] == main.IDENTITY_INSUFFICIENT_FRAMES_DETAIL
    assert result["identity"] == "insufficient_frames"
    assert state["dlib"] == []
    assert state["session"]["consecutive_face_mismatches"] == 0
    assert state["session"]["dead_reason"] is None
    line = next(r.getMessage() for r in caplog.records if "ENROLL_FACE_MATCH" in r.getMessage())
    assert "result=skipped" in line and "identity=insufficient_frames" in line
    assert "qualifying_frames=0" in line and "rejected=turned:6" in line


def test_a_skipped_step_passes_when_two_other_steps_can_still_carry_face_evidence(step):
    make, state = step
    session_id = make(prompts=("smile_turn_right", "blink_smile", "blink_nod"), liveness=[True] * 4)
    skipped = _verify(session_id, 0, frame_data=_frames(*(f"A#{n}@turned" for n in range(6))))
    assert (skipped["ok"], skipped["identity"]) == (True, "insufficient_frames"), skipped
    assert state["session"]["candidate_encodings"][0] is None
    # Step 2 checked; the last step must be checked too (2 of 3 needed).
    assert _verify(session_id, 1, frame_data=_frames(*(f"A#{n}" for n in range(6))))["ok"] is True
    last = _verify(session_id, 2, frame_data=_frames(*(f"A#{n}@turned" for n in range(6))))
    assert (last["ok"], last["identity"]) == (False, "insufficient_frames")
    assert state["session"]["consecutive_face_mismatches"] == 0
    final = _verify(session_id, 2, attempt_number=2, frame_data=_frames(*(f"A#{n}" for n in range(6))))
    assert final["ok"] is True, final
    assert state["collection"].document["face_encoding"] == pytest.approx(PEOPLE["A"])


def test_an_all_motion_capture_has_no_identity_frames(step):
    make, state = step
    session_id = make()
    labels = [f"A#{n}" for n in range(21)]
    for n in range(1, 21, 2):                    # a box jump at every other frame
        labels[n] = f"A#{n}@moved"
    result = _verify(session_id, 0, frame_data=_frames(*labels))
    assert result["identity"] == "insufficient_frames"
    assert state["dlib"] == []


def test_jump_forced_samples_are_capped_per_step():
    """The cap on dlib samples per step (join/gaze path): a face-box jump at
    every other frame asks for far more bracketing samples than allowed."""
    boxes = [
        (0, 100, 100, 0) if n % 2 == 0 else (30, 130, 130, 30) for n in range(21)
    ]
    positions, jumps = main._face_sample_positions(boxes, 3)
    assert jumps >= 10
    assert len(positions) == main.IDENTITY_MAX_SAMPLES_PER_STEP == 6


def test_blinks_and_an_open_mouth_are_not_identity_frames(step, caplog):
    make, state = step
    session_id = make(stored=PEOPLE["A"])
    labels = [f"A#{n}" for n in range(9)]
    labels[0], labels[4], labels[8] = "Afar#0@blink", "Afar#4@mouth", "Afar#8@mouth"
    result = _verify(session_id, 0, frame_data=_frames(*labels))
    assert result["ok"] is True, result
    assert not any(label.startswith("Afar") for label in state["dlib"])
    line = next(r.getMessage() for r in caplog.records if "ENROLL_FACE_SAMPLES" in r.getMessage())
    assert "rejected=eyes_closed:1,mouth_open:2" in line


def test_heartbeat_identity_samples_are_taken_only_between_prompts(step, monkeypatch):
    make, state = step
    session_id = make()
    session = state["session"]
    queued = []
    monkeypatch.setattr(main._FACE_WORK_EXECUTOR, "submit", lambda *args: queued.append(args))
    frame = main._decode_frame("frame:A#hb")
    session["action_awaiting_verify"] = [True, False]        # step 1 revealed
    main._process_monitor_frame(session, frame, 1000.0)
    assert queued == []
    session["action_awaiting_verify"] = [False, False]       # between prompts
    main._process_monitor_frame(session, frame, 2000.0)
    assert len(queued) == 1
    session["monitor_identity_pending"] = False
    session["last_monitor_encoding_ts"] = None
    main._process_monitor_frame(session, main._decode_frame("frame:A#hb2@mouth"), 9000.0)
    assert len(queued) == 1                                    # mouth open: not sampled


# ── replay shaped like live session 7577519e ──────────────────────────────

def _live_shaped_capture(turn_at, mouth_at=(), blink_at=(), total=26):
    """A real 26-frame step: frontal frames that encode as the template's
    person ("A"/"A2" jitter), a head movement whose frames dlib reads far
    away ("Afar", turned and jumping), and mouth-open / blink frames."""
    labels = [f"{'A' if n % 2 else 'A2'}#{n}" for n in range(total)]
    for n in turn_at:
        labels[n] = f"Afar#{n}@turned@moved"
    for n in mouth_at:
        labels[n] = f"Afar#{n}@mouth"
    for n in blink_at:
        labels[n] = f"Afar#{n}@blink"
    return labels


def test_replay_of_session_7577519e_now_passes(step, caplog):
    """Live: a re-enrollment of the same person (the gaze check matched them
    at 0.15-0.19 a minute later) ended face_mismatch after three steps at
    0.6770, 0.6876 and 0.8178: their identity samples included frames next to
    face-box jumps during the turn/nod (face_jumps up to 3) and the worst
    single sample decided. Identity frames are now still, frontal, eyes-open
    and mouth-closed, and the median decides."""
    make, state = step
    prompts = ("blink_turn_left", "nod_open_mouth_together", "smile_turn_right")
    session_id = make(stored=PEOPLE["A"], prompts=prompts)
    captures = [
        _live_shaped_capture(turn_at=(15, 16, 17), blink_at=(9, 20)),
        _live_shaped_capture(turn_at=(12, 13), mouth_at=(14, 15, 16, 21)),
        _live_shaped_capture(turn_at=(6, 7, 8, 9, 10), mouth_at=(11, 12)),
    ]
    results = [
        _verify(session_id, index, frame_data=_frames(*labels))
        for index, labels in enumerate(captures)
    ]

    for result in results:
        assert result["ok"] is True, result
    assert not any(label.startswith("Afar") for label in state["dlib"])
    assert state["session"]["consecutive_face_mismatches"] == 0
    assert state["session"]["dead_reason"] is None
    assert results[-1]["detail"] == "Liveness and face match passed"
    assert state["collection"].document["face_encoding"] == pytest.approx(
        [0.005] * 128, abs=0.006,
    )
    lines = [r.getMessage() for r in caplog.records if "ENROLL_FACE_MATCH" in r.getMessage()]
    assert len(lines) == 3 and all("result=match" in line for line in lines)
    assert all("worst_sample=" in line and "samples=" in line for line in lines)


def test_the_old_rules_would_have_failed_that_replay():
    """The same capture under the old sampling: jump-side frames and the
    single worst sample -> a mismatch, as live."""
    labels = _live_shaped_capture(turn_at=(12, 13), mouth_at=(14, 15, 16, 21))
    boxes = [
        (0, 100, 100, 0) if "@moved" not in label else (30, 130, 130, 30)
        for label in labels
    ]
    positions, _jumps = main._face_sample_positions(boxes, 3)
    encodings = [PEOPLE[labels[p].split("#")[0]] for p in positions]
    worst = max(sessions.l2_distance(PEOPLE["A"], e) for e in encodings)
    assert any(labels[p].startswith("Afar") for p in positions)
    assert worst > sessions.IDENTITY_MAX_DISTANCE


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
    assert state["dlib"] == ["A#0", "A#9", "A#14"]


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
    assert result["face_match"] is False
    assert state["session"]["consecutive_face_mismatches"] == 1
    assert result["dead_reason"] is None


# ── primary face: a small background detection is not a second person ─────

def _with_second_face(monkeypatch, ratio_for_label):
    """Wrap the fixture's MediaPipe stub: labels with a ratio get a second
    face of that area ratio next to the primary one."""
    stubbed = main.cv_engine.extract_landmarks_with_face_count

    def primary(frame):
        landmarks, count = stubbed(frame)
        ratio = ratio_for_label(frame.label)
        if landmarks is not None and ratio is not None:
            return landmarks, 2, ratio
        return landmarks, count, None

    monkeypatch.setattr(main.cv_engine, "extract_primary_face", primary)


def test_a_small_background_face_is_ignored(step, monkeypatch, caplog):
    make, state = step
    session_id = make()
    _with_second_face(monkeypatch, lambda label: 0.18 if "@ghost" in label else None)
    labels = [f"A#{n}@ghost" if n % 2 else f"A#{n}" for n in range(11)]
    result = _verify(session_id, 0, frame_data=_frames(*labels))

    assert result["ok"] is True, result
    line = next(r.getMessage() for r in caplog.records if "ENROLL_FACE_SAMPLES" in r.getMessage())
    assert "ignored_second_faces=5" in line
    assert "max_second_face_ratio=0.180" in line


def test_a_second_face_half_the_primary_size_fails_the_step(step, monkeypatch, caplog):
    make, state = step
    session_id = make()
    _with_second_face(monkeypatch, lambda label: 0.5 if "@guest" in label else None)
    labels = [f"A#{n}" for n in range(11)]
    labels[4] = "A#4@guest"
    result = _verify(session_id, 0, frame_data=_frames(*labels))

    assert result["ok"] is False
    assert result["detail"] == "Face encoding failed: multiple_faces_detected"
    assert state["session"]["dead_reason"] is None
    line = next(r.getMessage() for r in caplog.records if "ENROLL_MULTIPLE_FACES" in r.getMessage())
    assert "max_second_face_ratio=0.500" in line
    assert "min_ratio=0.50" in line


def test_extract_primary_face_returns_the_largest_face_and_the_area_ratio(monkeypatch):
    from types import SimpleNamespace

    def face(cx, size):
        corners = [(cx - size / 2, 0.5 - size / 2), (cx + size / 2, 0.5 + size / 2)]
        return SimpleNamespace(landmark=[SimpleNamespace(x=x, y=y, z=0.0) for x, y in corners])

    small, large = face(0.2, 0.1), face(0.6, 0.4)
    monkeypatch.setattr(
        cv_engine._face_mesh, "process",
        lambda _rgb: SimpleNamespace(multi_face_landmarks=[small, large]),
    )
    frame = np.zeros((10, 10, 3), np.uint8)
    landmarks, count, ratio = cv_engine.extract_primary_face(frame)

    assert count == 2
    assert landmarks[0].x == pytest.approx(0.4)        # the large face
    assert ratio == pytest.approx((0.1 * 0.1) / (0.4 * 0.4))
    monkeypatch.setattr(
        cv_engine._face_mesh, "process",
        lambda _rgb: SimpleNamespace(multi_face_landmarks=[large]),
    )
    assert cv_engine.extract_primary_face(frame)[1:] == (1, None)


@pytest.mark.parametrize("ratio, counted", [(0.49, 1), (0.5, 2), (0.9, 2)])
def test_enrollment_counts_a_second_face_only_from_half_the_primary_area(
    monkeypatch, ratio, counted,
):
    monkeypatch.setattr(
        main.cv_engine, "extract_primary_face", lambda _frame: ("face", 2, ratio),
    )
    assert main._enrollment_face(object()) == ("face", counted, ratio)
    assert main.ENROLLMENT_SECOND_FACE_MIN_AREA_RATIO == 0.5
