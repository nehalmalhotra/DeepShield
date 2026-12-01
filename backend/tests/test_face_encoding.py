import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from datetime import datetime, timezone

import api.face_utils as face_utils
import api.main as main
import database.mongo as mongo
import ml_signals
import sessions
from test_support import reveal_for_verify, stub_mediapipe


def _valid_encoding(offset=0.0):
    return np.arange(face_utils.ENCODING_DIM, dtype=np.float64) + offset


def test_get_face_encoding_converts_bgr_to_rgb_and_validates_result(monkeypatch):
    frame_bgr = np.zeros((8, 8, 3), dtype=np.uint8)
    frame_bgr[0, 0] = [10, 20, 30]
    captured = {}

    def fake_face_encodings(image_rgb):
        captured["image"] = image_rgb
        return [_valid_encoding()]

    monkeypatch.setattr(face_utils.face_recognition, "face_encodings", fake_face_encodings)

    encoding = face_utils.get_face_encoding(frame_bgr)

    assert captured["image"][0, 0].tolist() == [30, 20, 10]
    assert len(encoding) == face_utils.ENCODING_DIM
    assert all(np.isfinite(value) for value in encoding)


def test_get_face_encoding_serializes_native_face_recognition_calls(monkeypatch):
    active_calls = 0
    max_active_calls = 0
    state_lock = threading.Lock()

    def fake_face_encodings(_image):
        nonlocal active_calls, max_active_calls
        with state_lock:
            active_calls += 1
            max_active_calls = max(max_active_calls, active_calls)
        time.sleep(0.03)
        with state_lock:
            active_calls -= 1
        return [_valid_encoding()]

    monkeypatch.setattr(
        face_utils.face_recognition, "face_encodings", fake_face_encodings
    )
    frames = [np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(2)]

    with ThreadPoolExecutor(max_workers=2) as executor:
        encodings = list(executor.map(face_utils.get_face_encoding, frames))

    assert all(encoding == _valid_encoding().tolist() for encoding in encodings)
    assert max_active_calls == 1


def test_compute_encoding_delegates_to_shared_face_helper(monkeypatch):
    expected = _valid_encoding().tolist()
    monkeypatch.setattr(ml_signals, "get_face_encoding", lambda frame: expected)

    assert ml_signals.compute_encoding(np.zeros((8, 8, 3), dtype=np.uint8)) == expected


def test_get_face_encoding_rejects_no_face(monkeypatch):
    monkeypatch.setattr(face_utils.face_recognition, "face_encodings", lambda image: [])

    with pytest.raises(face_utils.FaceEncodingError, match="no_face_detected"):
        face_utils.get_face_encoding(np.zeros((8, 8, 3), dtype=np.uint8))


def test_get_face_encoding_rejects_multiple_faces(monkeypatch):
    monkeypatch.setattr(
        face_utils.face_recognition,
        "face_encodings",
        lambda image: [_valid_encoding(), _valid_encoding(1)],
    )

    with pytest.raises(face_utils.FaceEncodingError, match="multiple_faces_detected"):
        face_utils.get_face_encoding(np.zeros((8, 8, 3), dtype=np.uint8))


@pytest.mark.parametrize(
    "frame",
    [
        None,
        np.zeros((0, 8, 3), dtype=np.uint8),
        np.zeros((8, 8), dtype=np.uint8),
        np.zeros((8, 8, 4), dtype=np.uint8),
        np.zeros((8, 8, 3), dtype=np.float32),
    ],
)
def test_get_face_encoding_rejects_invalid_frames_without_model_call(frame, monkeypatch):
    monkeypatch.setattr(
        face_utils.face_recognition,
        "face_encodings",
        lambda image: pytest.fail("face_recognition must not receive an invalid frame"),
    )
    with pytest.raises(face_utils.FaceEncodingError, match="invalid_frame"):
        face_utils.get_face_encoding(frame)


@pytest.mark.parametrize(
    "encoding",
    [
        np.zeros(face_utils.ENCODING_DIM - 1),
        np.full(face_utils.ENCODING_DIM, np.nan),
        np.full(face_utils.ENCODING_DIM, np.inf),
    ],
)
def test_get_face_encoding_rejects_invalid_model_output(encoding, monkeypatch):
    monkeypatch.setattr(
        face_utils.face_recognition, "face_encodings", lambda image: [encoding]
    )

    with pytest.raises(face_utils.FaceEncodingError):
        face_utils.get_face_encoding(np.zeros((8, 8, 3), dtype=np.uint8))


def test_get_face_encoding_reports_model_failure(monkeypatch):
    def fail(_image):
        raise RuntimeError("model failed")

    monkeypatch.setattr(face_utils.face_recognition, "face_encodings", fail)

    with pytest.raises(
        face_utils.FaceEncodingError, match="face_encoding_generation_failed"
    ):
        face_utils.get_face_encoding(np.zeros((8, 8, 3), dtype=np.uint8))


def test_mean_encoding_averages_valid_vectors():
    first = _valid_encoding()
    second = _valid_encoding(2)

    mean = main._mean_encoding([first, second])

    assert mean == pytest.approx((first + second) / 2)
    assert len(mean) == face_utils.ENCODING_DIM
    assert all(np.isfinite(value) for value in mean)


def test_mean_encoding_returns_none_for_empty_input():
    assert main._mean_encoding([]) is None


@pytest.mark.parametrize(
    "encodings",
    [
        [_valid_encoding()[:-1]],
        [np.full(face_utils.ENCODING_DIM, np.nan)],
        [_valid_encoding(), np.full(face_utils.ENCODING_DIM, np.inf)],
    ],
)
def test_mean_encoding_rejects_invalid_vectors(encodings):
    with pytest.raises(face_utils.FaceEncodingError):
        main._mean_encoding(encodings)


class _MemoryCollection:
    def __init__(self):
        self.document = None

    def find_one(self, query):
        if self.document and self.document.get("phone") == query.get("phone"):
            return self.document
        return None

    def insert_one(self, document):
        self.document = dict(document)

    def update_one(self, query, update):
        document = self.find_one(query)
        if document is None:
            return
        for key, value in update.get("$set", {}).items():
            document[key] = value
        for key, value in update.get("$push", {}).items():
            document.setdefault(key, []).append(value)


def _face_points():
    import cv_engine

    return [cv_engine.Point(0.2, 0.2, 0.0), cv_engine.Point(0.8, 0.8, 0.0)]


@pytest.mark.parametrize(
    ("model_output", "expected_ok"),
    [
        ([_valid_encoding()], True),
        ([], False),
        ([_valid_encoding(), _valid_encoding(1)], False),
    ],
)
def test_enrollment_stores_only_a_valid_real_embedding(
    monkeypatch, model_output, expected_ok
):
    phone = "9876543210"
    session_id, session = sessions.create_session(phone=phone, prompt_count=1)
    session["prompts"][0] = "blink_smile"
    session["participant_id"] = "member-test"
    session["enrollment_consent"] = {
        "version": main.ENROLLMENT_CONSENT_VERSION,
        "consented_at": datetime.now(timezone.utc),
    }
    collection = _MemoryCollection()

    monkeypatch.setattr(main, "users_collection", collection)
    monkeypatch.setattr(main, "_decode_frame", lambda _data: np.zeros((8, 8, 3), np.uint8))
    stub_mediapipe(monkeypatch, lambda _frame: _face_points())
    monkeypatch.setattr(main.cv_engine, "validate_prompt", lambda *_args: True)
    monkeypatch.setattr(main, "_compute_reaction_ms", lambda *_args: None)
    monkeypatch.setattr(main, "_debug_metrics_enabled", lambda: False)
    calls = []

    def face_encodings(_image, known_face_locations=None, **_kwargs):
        calls.append(known_face_locations)
        return model_output

    monkeypatch.setattr(face_utils.face_recognition, "face_encodings", face_encodings)
    monkeypatch.setattr(
        face_utils.face_recognition, "face_locations",
        lambda *_a, **_k: pytest.fail("dlib's face detector must not run"),
    )

    try:
        result = main._do_verify_prompt(
            # Two frames: a step needs ENROLL_IDENTITY_MIN_FRAMES of them.
            phone, session_id, 0, ["frame", "frame"], [], [], [], None,
            **reveal_for_verify(main, phone, session_id, 0, 2),
        )
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert result["ok"] is expected_ok
    # The same known-box encoder as gaze/join: MediaPipe's box, dlib order.
    assert calls == [[(1, 7, 7, 1)]] * 2
    if expected_ok:
        assert collection.document["face_encoding"] == _valid_encoding().tolist()
        assert len(collection.document["face_encoding"]) == face_utils.ENCODING_DIM
    else:
        assert collection.document is None


def test_enrollment_frames_without_a_mediapipe_face_never_reach_dlib(monkeypatch):
    phone = "9876543210"
    session_id, session = sessions.create_session(phone=phone, prompt_count=1)
    session["prompts"][0] = "blink_smile"
    session["participant_id"] = "member-test"
    session["enrollment_consent"] = {
        "version": main.ENROLLMENT_CONSENT_VERSION,
        "consented_at": datetime.now(timezone.utc),
    }
    collection = _MemoryCollection()

    monkeypatch.setattr(main, "users_collection", collection)
    monkeypatch.setattr(
        main, "provisional_evidence_collection", mongo._InMemoryCollection()
    )
    monkeypatch.setattr(
        main, "_decode_frame",
        lambda data: (
            np.full((8, 8, 3), 1, np.uint8)
            if data == "frame-with-face"
            else np.full((1, 1, 3), 3, np.uint8)
            if data.startswith("frame-with-invalid-box")
            else np.full((8, 8, 3), 2, np.uint8)
        ),
    )
    stub_mediapipe(
        monkeypatch,
        lambda frame: _face_points() if frame[0, 0, 0] != 2 else None,
    )
    monkeypatch.setattr(main.cv_engine, "validate_prompt", lambda *_args: True)
    monkeypatch.setattr(main, "_compute_reaction_ms", lambda *_args: None)
    monkeypatch.setattr(main, "_debug_metrics_enabled", lambda: False)
    encoded = []

    def face_encodings(image, **_kwargs):
        encoded.append(int(image[0, 0, 0]))
        return [_valid_encoding()]

    monkeypatch.setattr(face_utils.face_recognition, "face_encodings", face_encodings)

    try:
        result = main._do_verify_prompt(
            phone, session_id, 0,
            [
                "frame-with-face",
                "frame-with-face",
                "frame-with-invalid-box-1",
                "frame-with-invalid-box-2",
                "frame-with-invalid-box-3",
                "frame-without-face",
            ],
            [1000.0, 1150.0, 1300.0, 1450.0, 1600.0, 1750.0], [], [], None,
            **reveal_for_verify(main, phone, session_id, 0, 6),
        )
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert result["ok"] is True, result
    assert encoded == [1, 1]
    assert collection.document["face_encoding"] == _valid_encoding().tolist()
