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
from test_support import reveal_for_verify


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
    monkeypatch.setattr(main.cv_engine, "extract_landmarks", lambda _frame: [object()])
    monkeypatch.setattr(main.cv_engine, "validate_prompt", lambda *_args: True)
    monkeypatch.setattr(main, "_compute_reaction_ms", lambda *_args: None)
    monkeypatch.setattr(main, "_debug_metrics_enabled", lambda: False)
    monkeypatch.setattr(
        face_utils.face_recognition,
        "face_encodings",
        lambda _image: model_output,
    )

    try:
        result = main._do_verify_prompt(
            phone, session_id, 0, ["frame"], [], [], [], None,
            **reveal_for_verify(main, phone, session_id, 0, 1),
        )
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert result["ok"] is expected_ok
    if expected_ok:
        assert collection.document["face_encoding"] == _valid_encoding().tolist()
        assert len(collection.document["face_encoding"]) == face_utils.ENCODING_DIM
    else:
        assert collection.document is None


def test_enrollment_skips_individual_frames_without_a_dlib_face(
    monkeypatch, caplog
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
    face_outputs = iter([[_valid_encoding()], []])

    monkeypatch.setattr(main, "users_collection", collection)
    monkeypatch.setattr(
        main, "provisional_evidence_collection", mongo._InMemoryCollection()
    )
    monkeypatch.setattr(main, "_decode_frame", lambda _data: np.zeros((8, 8, 3), np.uint8))
    monkeypatch.setattr(main.cv_engine, "extract_landmarks", lambda _frame: [object()])
    monkeypatch.setattr(main.cv_engine, "validate_prompt", lambda *_args: True)
    monkeypatch.setattr(main, "_compute_reaction_ms", lambda *_args: None)
    monkeypatch.setattr(main, "_debug_metrics_enabled", lambda: False)
    monkeypatch.setattr(
        face_utils.face_recognition,
        "face_encodings",
        lambda _image: next(face_outputs),
    )

    try:
        with caplog.at_level("INFO", logger="deepshield"):
            result = main._do_verify_prompt(
                phone,
                session_id,
                0,
                ["frame-with-face", "frame-without-dlib-face"],
                [1000.0, 1150.0],
                [],
                [],
                None,
                **reveal_for_verify(main, phone, session_id, 0, 2),
            )
    finally:
        sessions.SESSIONS.pop(session_id, None)

    assert result["ok"] is True
    assert collection.document["face_encoding"] == _valid_encoding().tolist()
    assert any(
        "candidate_frames=2 valid_encodings=1 no_face_frames=1" in record.getMessage()
        for record in caplog.records
    )
