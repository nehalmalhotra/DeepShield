from collections import namedtuple
import copy
from datetime import datetime, timezone
import logging

import numpy as np
import pytest

import api.main as main
import database.mongo as mongo
import ml_signals
import sessions
from test_support import reveal_for_verify, stub_encoder, stub_mediapipe


PHONE = "+919876543210"
PROMPTS = ["blink_smile", "blink_nod"]
Point = namedtuple("Point", "x y z")


class _MemoryCollection:
    def __init__(self, document=None, fail_profile_update=False):
        self.document = dict(document) if document else None
        self.fail_profile_update = fail_profile_update
        self.updates = []

    def find_one(self, query):
        if not self.document:
            return None
        for key, value in query.items():
            if isinstance(value, dict) and "$exists" in value:
                if (key in self.document) != bool(value["$exists"]):
                    return None
            elif self.document.get(key) != value:
                return None
        return self.document

    def insert_one(self, document):
        self.document = dict(document)

    def update_one(self, query, update):
        self.updates.append((dict(query), update))
        if self.fail_profile_update and "behavioral_profile" in update.get("$set", {}):
            raise mongo.PyMongoError("simulated write failure")
        document = self.find_one(query)
        if document is None:
            return type("UpdateResult", (), {"matched_count": 0})()
        for key, value in update.get("$set", {}).items():
            document[key] = value
        for key, value in update.get("$push", {}).items():
            document.setdefault(key, []).append(value)
        return type("UpdateResult", (), {"matched_count": 1})()


def _assert_current_template_marker(document):
    """A new template records how it was made (finding G)."""
    from api.face_utils import FACE_TEMPLATE_PROVENANCE

    marker = document["face_encoding_provenance"]
    assert {k: v for k, v in marker.items() if k != "recorded_at"} == FACE_TEMPLATE_PROVENANCE
    assert marker["encoder"] == "dlib_resnet_128d"
    assert marker["box_source"] == "mediapipe_face_mesh"
    assert marker["landmark_model"] == "dlib_5_point_small"
    assert marker["num_jitters"] == 1
    assert isinstance(marker["recorded_at"], datetime)


def _landmarks(eye_opening=0.04):
    points = [Point(0.5, 0.5, 0.0) for _ in range(478)]
    for index, x, y in (
        (234, 0.2, 0.5), (454, 0.8, 0.5),
        (10, 0.5, 0.25), (152, 0.5, 0.75),
        (1, 0.5, 0.5),
        (61, 0.4, 0.6), (291, 0.6, 0.6),
        # Lips 0.02 apart: closed for the identity-frame check (<= 0.025).
        (13, 0.5, 0.60), (14, 0.5, 0.62),
    ):
        points[index] = Point(x, y, 0.0)

    half_opening = eye_opening / 2.0
    for index, x, y in (
        (33, 0.30, 0.4), (133, 0.40, 0.4),
        (160, 0.33, 0.4 - half_opening), (158, 0.37, 0.4 - half_opening),
        (153, 0.37, 0.4 + half_opening), (144, 0.33, 0.4 + half_opening),
        (362, 0.60, 0.4), (263, 0.70, 0.4),
        (385, 0.63, 0.4 - half_opening),
        (387, 0.67, 0.4 - half_opening),
        (373, 0.67, 0.4 + half_opening),
        (380, 0.63, 0.4 + half_opening),
        # The lid points cv_engine.eye_openness reads (eye width 0.10):
        # open at the default 0.04, closed for a blink-sized opening.
        (159, 0.35, 0.4 - half_opening), (145, 0.35, 0.4 + half_opening),
        (386, 0.65, 0.4 - half_opening), (374, 0.65, 0.4 + half_opening),
    ):
        points[index] = Point(x, y, 0.0)
    return points


class _LabelledFrame(np.ndarray):
    label = ""


def _setup_enrollment(
    monkeypatch,
    document=None,
    embeddings=None,
    liveness=None,
    collection=None,
    fail_profile_update=False,
    prompts=None,
):
    prompt_names = list(prompts or PROMPTS)
    session_id, session = sessions.create_session(
        phone=PHONE, prompt_count=len(prompt_names)
    )
    session["prompts"] = prompt_names
    if "occlusion" not in prompt_names:
        # These stubs fake face actions only; a retry that drew the occlusion
        # action (hands + clear/occluded/clear frames) could never pass them.
        monkeypatch.setattr(sessions, "ENROLLMENT_PROMPTS", list(sessions.PROMPTS))
    session["participant_id"] = (
        document.get("member_id", "member-test") if document else "member-test"
    )
    session["enrollment_consent"] = {
        "version": main.ENROLLMENT_CONSENT_VERSION,
        "consented_at": datetime.now(timezone.utc),
    }
    collection = collection or _MemoryCollection(
        document, fail_profile_update=fail_profile_update
    )
    monkeypatch.setattr(
        main, "provisional_evidence_collection", mongo._InMemoryCollection()
    )
    frames = iter(embeddings or [])
    prompt_results = iter(liveness or [True] * len(prompt_names))
    decoded_frames = {}
    step_embeddings = {}

    def decode_frame(data):
        if data not in decoded_frames:
            decoded_frames[data] = len(decoded_frames) + 1
        frame = np.full(
            (8, 8, 3), decoded_frames[data] % 256, dtype=np.uint8
        ).view(_LabelledFrame)
        frame.label = data
        return frame

    def encode(frame):
        # One embedding per step attempt: every sampled frame of
        # "prompt-I-attempt-A-frame-N" encodes to the same face.
        label = getattr(frame, "label", "")
        key = (
            label.rsplit("-frame-", 1)[0]
            if label.startswith("prompt-") and "-frame-" in label else label
        )
        if key not in step_embeddings:
            step_embeddings[key] = next(frames)
        return step_embeddings[key]

    monkeypatch.setattr(main, "users_collection", collection)
    monkeypatch.setattr(main, "_decode_frame", decode_frame)
    stub_mediapipe(monkeypatch, lambda _frame: _landmarks())
    monkeypatch.setattr(main.cv_engine, "validate_prompt", lambda *_args: next(prompt_results))
    monkeypatch.setattr(main, "_compute_reaction_ms", lambda *_args: None)
    monkeypatch.setattr(main, "_debug_metrics_enabled", lambda: False)
    stub_encoder(monkeypatch, encode)
    return session_id, session, collection


def _verify(
    session_id,
    index,
    attempt_number=1,
    frame_data=None,
    include_monotonic=True,
    monitor_data=None,
    reveal=True,
    frame_interval_ms=140.0,
):
    """Reveal step `index` (a new attempt) and submit an on-time capture.
    reveal=False re-submits against the previous reveal instead."""
    # Two frames: a step needs ENROLL_IDENTITY_MIN_FRAMES identity frames.
    frame_data = frame_data or [
        f"prompt-{index}-attempt-{attempt_number}-frame-{frame_index}"
        for frame_index in range(2)
    ]
    frame_indices = list(range(len(frame_data)))
    kwargs = {
        "frame_ids": [
            f"{session_id}:{index}:{attempt_number}:{frame_index}"
            for frame_index in frame_indices
        ],
        "frame_indices": frame_indices,
        "attempt_number": attempt_number,
    }
    if reveal:
        timing = reveal_for_verify(
            main, PHONE, session_id, index, len(frame_data),
            reveal_monotonic_ms=float(index * 10000 + attempt_number * 1000),
            frame_interval_ms=frame_interval_ms,
        )
        assert timing["attempt_number"] == attempt_number
        kwargs.update(timing)
    if not include_monotonic:
        kwargs.pop("monotonic_timestamps", None)
        kwargs.pop("reveal_received_monotonic_ms", None)
    return main._do_verify_prompt(
        PHONE,
        session_id,
        index,
        frame_data,
        [
            float(index * 10000 + attempt_number * 1000 + frame_index * 140)
            for frame_index in frame_indices
        ],
        monitor_data or [],
        [float(index * 10000 + frame_index * 1000) for frame_index in range(len(monitor_data or []))],
        None,
        **kwargs,
    )


def test_verify_prompt_logs_processing_stages(monkeypatch, caplog):
    session_id, _session, _collection = _setup_enrollment(
        monkeypatch, embeddings=[[0.0] * 128]
    )

    try:
        with caplog.at_level(logging.INFO, logger="deepshield"):
            result = _verify(session_id, 0)
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert result["ok"] is True, result
    messages = [record.getMessage() for record in caplog.records]
    for stage in (
        "verify_prompt.frame_decode",
        "verify_prompt.face_mesh",
        "verify_prompt.behavioral_features",
        "verify_prompt.prompt_evaluation",
        "verify_prompt.reaction_calculation",
        "verify_prompt.face_encoding",
        "verify_prompt.mean_face_encoding",
        "verify_prompt.provisional_evidence_write",
    ):
        assert any(
            f"stage={stage}" in message and "completed" in message
            for message in messages
        )


def test_verify_prompt_logs_exception_and_closes_attempt(monkeypatch, caplog):
    session_id, session, _collection = _setup_enrollment(monkeypatch)

    def fail_decode(_data):
        raise RuntimeError("decoder diagnostic test")

    monkeypatch.setattr(main, "_decode_frame", fail_decode)
    try:
        with caplog.at_level(logging.ERROR, logger="deepshield"):
            with pytest.raises(RuntimeError, match="decoder diagnostic test"):
                _verify(session_id, 0)
    finally:
        sessions.SESSIONS.pop(session_id, None)

    attempt = session["behavioral_attempts"][(0, 1)]
    assert attempt["closed"] is True
    assert "stage=verify_prompt.frame_decode" in caplog.text
    assert "Traceback (most recent call last)" in caplog.text
    assert "decoder diagnostic test" in caplog.text


def test_partial_enrollment_does_not_commit_after_final_prompt_fails(monkeypatch):
    session_id, _session, collection = _setup_enrollment(
        monkeypatch,
        document={"phone": PHONE, "name": "Example", "member_id": "member-1"},
        embeddings=[[0.0] * 128] * 2,
        liveness=[True, False],
    )

    try:
        first = _verify(session_id, 0)
        final = _verify(session_id, 1)
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert first["ok"] is True
    assert final["ok"] is False
    assert "face_encoding" not in collection.document
    assert "baseline" not in collection.document
    assert "enrollment_consent" not in collection.document
    assert collection.document["member_id"] == "member-1"
    evidence = main.provisional_evidence_collection.find({})
    assert len(evidence) == 2
    assert all(item["verification_state"] == "provisional" for item in evidence)
    assert all(item["participant_id"] == "member-1" for item in evidence)
    assert all("frames" not in item and "face_encoding" not in item for item in evidence)
    assert all("landmarks" not in item and "features" not in item for item in evidence)


def test_development_partial_save_waits_for_two_face_checked_steps(monkeypatch):
    """A development partial enrollment needs ENROLLMENT_MIN_FACE_EVIDENCE_STEPS
    steps whose face was checked: one passed step saves nothing."""
    session_id, _session, collection = _setup_enrollment(
        monkeypatch,
        document={"phone": PHONE, "name": "Example", "member_id": "member-1"},
        embeddings=[[0.0] * 128, [0.0] * 128],
        prompts=["blink_smile", "blink_nod", "blink_turn_left"],
    )

    try:
        first = _verify(session_id, 0)
        assert (first["ok"], first["detail"]) == (True, "Enrollment prompt passed"), first
        assert "face_encoding" not in collection.document
        second = _verify(session_id, 1)
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert second["ok"] is True, second
    assert second["detail"] == "Development-only partial face enrollment saved"
    assert collection.document["face_encoding"] == pytest.approx([0.0] * 128)
    _assert_current_template_marker(collection.document)
    assert collection.document["identity_verification"] == {
        "status": "incomplete",
        "checks_passed": 2,
        "checks_required": 3,
        "verified_at": None,
        "development_only": True,
    }
    assert collection.document["enrollment_consent"]["version"] == (
        main.ENROLLMENT_CONSENT_VERSION
    )
    assert "behavioral_profile" not in collection.document
    assert main._identity_verification_summary(collection.document) == {
        "status": "incomplete",
        "checks_passed": 2,
        "checks_required": 3,
        "call_eligible": True,
        "call_checks_required": 1,
        "development_partial_access": True,
    }


def test_development_two_of_three_updates_identity_without_replacing_existing_profile(
    monkeypatch,
):
    existing_encoding = [0.0] * 128
    existing_profile = {
        "version": 1,
        "status": "provisional",
        "sessions_count": 1,
        "enrollment_sessions": [{"session_id": "previous-session"}],
    }
    session_id, _session, collection = _setup_enrollment(
        monkeypatch,
        document={
            "phone": PHONE,
            "name": "Example",
            "member_id": "member-1",
            "face_encoding": existing_encoding,
            "identity_verification": {
                "status": "incomplete",
                "checks_passed": 0,
                "checks_required": 3,
                "verified_at": None,
            },
            "behavioral_profile": copy.deepcopy(existing_profile),
        },
        embeddings=[[0.01] * 128, [0.02] * 128],
        prompts=["blink_smile", "blink_nod", "blink_turn_left"],
    )

    try:
        first = _verify(session_id, 0)
        second = _verify(session_id, 1)
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert first["ok"] is True
    assert second["ok"] is True
    assert collection.document["identity_verification"] == {
        "status": "incomplete",
        "checks_passed": 2,
        "checks_required": 3,
        "verified_at": None,
        "development_only": True,
    }
    assert collection.document["face_encoding"] == existing_encoding
    assert collection.document["behavioral_profile"] == existing_profile
    assert main._identity_verification_summary(collection.document)["call_eligible"] is True


def test_production_does_not_persist_partial_face_enrollment(monkeypatch):
    monkeypatch.setattr(main, "APP_ENV", "production")
    monkeypatch.setenv("APP_ENV", "production")
    session_id, _session, collection = _setup_enrollment(
        monkeypatch,
        document={"phone": PHONE, "name": "Example", "member_id": "member-1"},
        embeddings=[[0.0] * 128],
        prompts=["blink_smile", "blink_nod", "blink_turn_left"],
    )

    try:
        result = _verify(session_id, 0)
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert result["ok"] is True, result
    assert "face_encoding" not in collection.document
    assert "identity_verification" not in collection.document
    assert "behavioral_profile" not in collection.document


def test_inconsistent_prompt_encodings_do_not_commit_profile(monkeypatch):
    session_id, session, collection = _setup_enrollment(
        monkeypatch,
        document={"phone": PHONE, "name": "Example"},
        embeddings=[[0.0] * 128, [1.0] * 128],
    )

    try:
        first = _verify(session_id, 0)
        final = _verify(session_id, 1)
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert first["ok"] is True
    assert final["ok"] is False
    assert final["face_match"] is False
    # One mismatched step fails only that step; it is retried.
    assert session["consecutive_face_mismatches"] == 1
    assert session["dead_reason"] is None
    assert "face_encoding" not in collection.document


@pytest.mark.parametrize(
    "embeddings, expected_ok, expected_dead",
    [
        ([[0.0] * 128] * 6, True, False),
        # A different face after the hand: the step fails, the session goes on.
        ([[0.0] * 128] * 3 + [[1.0] * 128] * 3, False, False),
    ],
)
def test_occlusion_requires_the_same_face_before_and_after(
    monkeypatch, embeddings, expected_ok, expected_dead,
):
    session_id, session, collection = _setup_enrollment(
        monkeypatch,
        document={"phone": PHONE, "name": "Example"},
        embeddings=embeddings,
        prompts=["occlusion"],
    )
    hand = [
        Point(0.40 + (index % 7) * 0.03, 0.30 + (index // 7) * 0.12, 0.0)
        for index in range(21)
    ]
    monkeypatch.setattr(
        main.cv_engine, "extract_hand_landmarks",
        lambda frame: [hand] if 4 <= int(frame[0, 0, 0]) <= 6 else [],
    )
    frames = [f"occlusion-frame-{index}" for index in range(9)]

    try:
        result = _verify(session_id, 0, frame_data=frames)
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert result["ok"] is expected_ok
    assert result["session_dead"] is expected_dead
    if not expected_ok:
        assert result["face_match"] is False
        assert session["consecutive_face_mismatches"] == 1
        assert session["dead_reason"] is None
        assert "face_encoding" not in collection.document
        assert "identity_verification" not in collection.document


def test_failed_identity_continuity_does_not_commit_profile(monkeypatch):
    session_id, session, collection = _setup_enrollment(
        monkeypatch,
        document={"phone": PHONE, "name": "Example"},
        embeddings=[[0.0] * 128, [0.01] * 128],
    )
    session["continuity_broken"] = True

    try:
        _verify(session_id, 0)
        final = _verify(session_id, 1)
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert final["ok"] is False
    assert final["detail"] == "session_integrity_failed"
    assert "face_encoding" not in collection.document
    assert "behavioral_profile" not in collection.document


def test_complete_enrollment_saves_face_and_provisional_behavioral_profile(monkeypatch):
    session_id, _session, collection = _setup_enrollment(
        monkeypatch,
        document={"phone": PHONE, "name": "Example", "member_id": "member-1"},
        embeddings=[[0.0] * 128, [0.01] * 128],
    )

    try:
        first = _verify(session_id, 0)
        final = _verify(session_id, 1)
        replay = _verify(session_id, 1, reveal=False)
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert first["ok"] is True
    assert final["ok"] is True
    assert replay["detail"] == "enrollment_already_completed"
    assert collection.document["face_encoding"] == pytest.approx([0.005] * 128)
    _assert_current_template_marker(collection.document)
    assert "baseline" not in collection.document
    profile = collection.document["behavioral_profile"]
    assert profile["version"] == 1
    assert profile["status"] == "provisional"
    assert profile["sessions_count"] == 1
    assert profile["total_observations"] == 4   # 2 frames per step
    assert profile["features"]["eye"]["normalized_ear"]["count"] == 4   # 2 frames per step
    assert profile["features"]["eye"]["normalized_ear"]["mean"] == pytest.approx(0.4)
    assert profile["quality"]["prompts_completed"] == 2
    assert profile["quality"]["successful_attempts"] == 2
    assert collection.document["identity_verification"] == {
        "status": "incomplete",
        "checks_passed": 2,
        "checks_required": 3,
        "verified_at": None,
    }
    assert len(profile["enrollment_sessions"][0]["prompt_summaries"]) == 2
    assert len(profile["enrollment_sessions"][0]["attempt_summaries"]) == 2
    assert "observations" not in profile["enrollment_sessions"][0]
    # The resolution the landmarks were normalized against is stored.
    assert profile["capture_resolution"] == {"width": 8, "height": 8}
    assert profile["enrollment_sessions"][0]["capture_resolution"] == {"width": 8, "height": 8}
    assert collection.document["enrollment_consent"]["version"] == main.ENROLLMENT_CONSENT_VERSION
    assert all(
        item["verification_state"] == "verified"
        for item in main.provisional_evidence_collection.find({})
    )
    profile_update = next(
        update for _query, update in collection.updates
        if "behavioral_profile" in update.get("$set", {})
    )
    assert set(profile_update["$set"]) == {
        "face_encoding",
        "face_encoding_provenance",
        "behavioral_profile",
        "identity_verification",
        "enrollment_consent",
    }
    assert collection.document["member_id"] == "member-1"


def test_successful_reenrollment_appends_history_and_preserves_baseline(monkeypatch):
    existing_encoding = [0.0] * 128
    existing_baseline = {"reaction": 0.4}
    session_id, _session, collection = _setup_enrollment(
        monkeypatch,
        document={
            "phone": PHONE,
            "name": "Example",
            "member_id": "member-1",
            "face_encoding": existing_encoding,
            "baseline": existing_baseline,
        },
        embeddings=[[0.01] * 128, [0.02] * 128],
    )

    try:
        first = _verify(session_id, 0)
        final = _verify(session_id, 1)
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert first["ok"] is True
    assert final["ok"] is True
    assert collection.document["face_encoding"] == pytest.approx([0.015] * 128)
    assert collection.document["baseline"] == existing_baseline
    assert collection.document["member_id"] == "member-1"
    profile = collection.document["behavioral_profile"]
    assert profile["sessions_count"] == 1
    assert len(profile["enrollment_sessions"]) == 1
    assert profile["status"] == "provisional"


def test_failed_reenrollment_preserves_existing_face_and_baseline(monkeypatch):
    existing_encoding = [0.0] * 128
    existing_baseline = {"reaction": 0.4}
    session_id, _session, collection = _setup_enrollment(
        monkeypatch,
        document={
            "phone": PHONE,
            "name": "Example",
            "face_encoding": list(existing_encoding),
            "baseline": dict(existing_baseline),
        },
        embeddings=[[0.01] * 128] * 2,
        liveness=[True, False],
    )

    try:
        first = _verify(session_id, 0)
        final = _verify(session_id, 1)
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert first["ok"] is True
    assert final["ok"] is False
    assert collection.document["face_encoding"] == existing_encoding
    # The kept (legacy) template gains no marker it was not made with.
    assert "face_encoding_provenance" not in collection.document
    assert collection.document["baseline"] == existing_baseline


def test_failed_enrollment_does_not_create_behavioral_profile(monkeypatch):
    session_id, _session, collection = _setup_enrollment(
        monkeypatch,
        document={"phone": PHONE, "name": "Example"},
        embeddings=[[0.0] * 128] * 2,
        liveness=[True, False],
    )

    try:
        first = _verify(session_id, 0)
        final = _verify(session_id, 1)
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert first["ok"] is True
    assert final["ok"] is False
    assert "face_encoding" not in collection.document
    assert "behavioral_profile" not in collection.document


def test_incomplete_reenrollment_does_not_modify_existing_behavioral_profile(
    monkeypatch,
):
    existing_profile = {
        "version": 1,
        "status": "provisional",
        "created_at": "previous",
        "updated_at": "previous",
        "sessions_count": 1,
        "total_observations": 0,
        "features": {},
        "quality": {},
        "enrollment_sessions": [{"session_id": "previous-session"}],
    }
    session_id, _session, collection = _setup_enrollment(
        monkeypatch,
        document={
            "phone": PHONE,
            "name": "Example",
            "face_encoding": [0.0] * 128,
            "behavioral_profile": copy.deepcopy(existing_profile),
        },
        embeddings=[[0.01] * 128] * 2,
        liveness=[True, False],
    )

    try:
        _verify(session_id, 0)
        result = _verify(session_id, 1)
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert result["ok"] is False
    assert collection.document["behavioral_profile"] == existing_profile


def test_successful_enrollment_excludes_failed_attempts_from_profile(monkeypatch):
    session_id, _session, collection = _setup_enrollment(
        monkeypatch,
        document={"phone": PHONE, "name": "Example"},
        embeddings=[[0.0] * 128, [0.01] * 128, [0.02] * 128],
        liveness=[False, True, True],
    )

    try:
        failed_attempt = _verify(session_id, 0, attempt_number=1)
        retry = _verify(session_id, 0, attempt_number=2)
        final = _verify(session_id, 1)
    finally:
        sessions.SESSIONS.pop(session_id, None)

    profile = collection.document["behavioral_profile"]
    attempts = profile["enrollment_sessions"][0]["attempt_summaries"]
    assert failed_attempt["ok"] is False
    assert retry["ok"] is True
    assert final["ok"] is True
    assert [(item["prompt_index"], item["attempt_number"]) for item in attempts] == [
        (0, 2), (1, 1)
    ]
    assert profile["quality"]["total_received_frames"] == 4   # 2 frames per step
    assert profile["quality"]["successful_attempts"] == 2
    evidence = {
        (item["prompt_index"], item["attempt_number"]): item
        for item in main.provisional_evidence_collection.find({})
    }
    assert evidence[(0, 1)]["verification_state"] == "provisional"
    assert evidence[(0, 2)]["verification_state"] == "verified"
    assert evidence[(1, 1)]["verification_state"] == "verified"


def test_duplicate_frames_are_not_counted_as_measurements(monkeypatch):
    session_id, _session, collection = _setup_enrollment(
        monkeypatch,
        document={"phone": PHONE, "name": "Example"},
        embeddings=[[0.0] * 128, [0.0] * 128, [0.01] * 128],
    )

    try:
        first = _verify(session_id, 0, frame_data=["same-frame", "same-frame"])
        final = _verify(session_id, 1)
    finally:
        sessions.SESSIONS.pop(session_id, None)

    profile = collection.document["behavioral_profile"]
    assert first["ok"] is True
    assert final["ok"] is True
    # Step 0: two identical frames (one counted); step 1: two frames.
    assert profile["total_observations"] == 3
    assert profile["features"]["eye"]["normalized_ear"]["count"] == 3
    assert profile["quality"]["total_received_frames"] == 4
    assert profile["quality"]["valid_frames"] == 3
    assert profile["quality"]["duplicate_frames"] == 1


def test_missing_consent_blocks_capture_and_face_commit(monkeypatch):
    session_id, session, collection = _setup_enrollment(
        monkeypatch,
        document={"phone": PHONE, "name": "Example"},
        embeddings=[[0.0] * 128] * 2,
    )
    session["enrollment_consent"] = None
    decoded = []
    monkeypatch.setattr(main, "_decode_frame", lambda _data: decoded.append(True))

    try:
        result = _verify(session_id, 0)
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert (result["ok"], result["detail"]) == (False, "enrollment_consent_required")
    assert not decoded
    assert "face_encoding" not in collection.document
    assert main.provisional_evidence_collection.find({}) == []


def test_oversized_frame_count_consumes_attempt_and_retry_uses_next_number(monkeypatch):
    session_id, _session, _collection = _setup_enrollment(
        monkeypatch,
        document={"phone": PHONE, "name": "Example"},
        embeddings=[[0.0] * 128],
    )
    too_many = _verify(
        session_id,
        0,
        attempt_number=1,
        frame_data=[f"frame-{index}" for index in range(main.MAX_FRAMES_PER_REQUEST)],
        monitor_data=["monitor-frame"],
        frame_interval_ms=30.0,   # 120 frames inside the 4 s window
    )

    try:
        retry = _verify(session_id, 0, attempt_number=2)
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert too_many["detail"] == "too_many_frames"
    assert retry["ok"] is True
    attempts = main.provisional_evidence_collection.find({})
    assert {item["attempt_number"] for item in attempts} == {1, 2}


def test_reveal_reports_the_server_expected_retry_number(monkeypatch):
    session_id, _session, _collection = _setup_enrollment(
        monkeypatch,
        document={"phone": PHONE, "name": "Example"},
        embeddings=[[0.0] * 128],
        liveness=[False],
    )

    try:
        failed = _verify(session_id, 0, attempt_number=1)
        reveal = main._do_reveal(session_id, 0, PHONE)
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert failed["ok"] is False
    assert reveal["next_attempt_number"] == 2


def test_replayed_attempt_cannot_reprocess_or_replace_evidence(monkeypatch):
    session_id, _session, _collection = _setup_enrollment(
        monkeypatch,
        document={"phone": PHONE, "name": "Example"},
        embeddings=[[0.0] * 128] * 2,
        liveness=[False, True],
    )

    try:
        failed = _verify(session_id, 0, attempt_number=1)
        # A second verify against the same reveal is refused outright.
        replay = _verify(
            session_id,
            0,
            attempt_number=1,
            frame_data=["replayed-with-new-content"],
            reveal=False,
        )
        retry = _verify(session_id, 0, attempt_number=2)
    finally:
        sessions.SESSIONS.pop(session_id, None)

    evidence = main.provisional_evidence_collection.find({})
    assert failed["ok"] is False
    assert replay["detail"] == "not_revealed"
    assert retry["ok"] is True
    assert len(evidence) == 2
    first = next(item for item in evidence if item["attempt_number"] == 1)
    assert first["failure_reasons"] == ["liveness_failed"]


def test_a_capture_without_timing_is_refused_and_costs_the_attempt(monkeypatch):
    """Capture timing (frame monotonic times + the reveal's arrival time) is
    required now: without it the response window cannot be checked."""
    session_id, session, collection = _setup_enrollment(
        monkeypatch,
        document={"phone": PHONE, "name": "Example"},
        embeddings=[[0.0] * 128],
    )

    try:
        result = _verify(session_id, 0, include_monotonic=False)
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert result["ok"] is False
    assert result["detail"] == "capture_timing_required"
    assert result["attempt"] == 1
    assert result["session_dead"] is False
    assert "face_encoding" not in collection.document


def test_persistence_failure_does_not_report_enrollment_success(monkeypatch):
    session_id, _session, collection = _setup_enrollment(
        monkeypatch,
        document={"phone": PHONE, "name": "Example"},
        embeddings=[[0.0] * 128, [0.01] * 128],
        fail_profile_update=True,
    )

    try:
        _verify(session_id, 0)
        final = _verify(session_id, 1)
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert final["ok"] is False
    assert final["detail"] == "enrollment_profile_not_committed"
    assert "face_encoding" not in collection.document
    assert "behavioral_profile" not in collection.document


def test_concurrent_profile_change_is_not_overwritten(monkeypatch):
    class ConcurrentCollection(_MemoryCollection):
        def update_one(self, query, update):
            if "behavioral_profile" in update.get("$set", {}):
                self.document["face_encoding"] = [0.5] * 128
                self.document["behavioral_profile"] = {
                    "version": 1,
                    "status": "provisional",
                    "created_at": "concurrent",
                    "updated_at": "concurrent",
                    "sessions_count": 0,
                    "total_observations": 0,
                    "features": {},
                    "quality": {},
                    "enrollment_sessions": [],
                }
            return super().update_one(query, update)

    collection = ConcurrentCollection({"phone": PHONE, "name": "Example"})
    session_id, _session, _collection = _setup_enrollment(
        monkeypatch,
        embeddings=[[0.0] * 128, [0.01] * 128],
        collection=collection,
    )

    try:
        _verify(session_id, 0)
        final = _verify(session_id, 1)
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert final["ok"] is False
    assert collection.document["face_encoding"] == [0.5] * 128
    assert collection.document["behavioral_profile"]["created_at"] == "concurrent"


def test_reenrollment_appends_successful_session_without_erasing_history(monkeypatch):
    first_id, first_session, collection = _setup_enrollment(
        monkeypatch,
        document={"phone": PHONE, "name": "Example", "member_id": "member-1"},
        embeddings=[[0.0] * 128, [0.01] * 128],
    )
    try:
        _verify(first_id, 0)
        first_result = _verify(first_id, 1)
        first_profile = copy.deepcopy(collection.document["behavioral_profile"])
    finally:
        sessions.SESSIONS.pop(first_id, None)

    second_id, _second_session, collection = _setup_enrollment(
        monkeypatch,
        document=collection.document,
        embeddings=[[0.02] * 128, [0.03] * 128],
        collection=collection,
    )
    try:
        _verify(second_id, 0)
        second_result = _verify(second_id, 1)
    finally:
        sessions.SESSIONS.pop(second_id, None)

    profile = collection.document["behavioral_profile"]
    assert first_result["ok"] is True
    assert second_result["ok"] is True
    assert profile["sessions_count"] == 2
    assert len(profile["enrollment_sessions"]) == 2
    assert profile["enrollment_sessions"][0] == first_profile["enrollment_sessions"][0]
    assert profile["total_observations"] == 8   # 2 frames per step
    assert collection.document["member_id"] == "member-1"
