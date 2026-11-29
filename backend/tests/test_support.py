import base64

import cv2
import numpy as np


_ok, _jpeg = cv2.imencode(".jpg", np.zeros((16, 16, 3), dtype=np.uint8))
if not _ok:
    raise RuntimeError("could_not_create_test_jpeg")

VALID_JPEG_DATA_URL = (
    "data:image/jpeg;base64,"
    + base64.b64encode(_jpeg.tobytes()).decode("ascii")
)


def stub_face_pipeline(monkeypatch, main_module, encode):
    """Every frame shows exactly one MediaPipe face; dlib's encoding of it
    (at that face's box) is `encode(frame)`, which may raise
    FaceEncodingError like the real encoder."""
    from cv_engine import Point

    points = [Point(0.3, 0.3, 0.0), Point(0.7, 0.7, 0.0)]
    points += [Point(0.5, 0.5, 0.0)] * 476
    monkeypatch.setattr(
        main_module.cv_engine,
        "extract_landmarks_with_face_count",
        lambda _frame: (points, 1),
    )
    monkeypatch.setattr(
        main_module.ml_signals,
        "compute_encoding_at",
        lambda frame, _location: encode(frame),
    )


def reveal_for_verify(main_module, phone, session_id, index, frame_count,
                      reveal_monotonic_ms=1000.0, frame_interval_ms=140.0):
    """Reveal action step `index` as the client would and return the
    verify-prompt keyword arguments for an on-time capture of `frame_count`
    frames inside the response window.

    The server's reveal time is back-dated by the capture span, as if the
    user had just spent that long performing the action.
    """
    import sessions

    revealed = main_module._do_reveal(session_id, index, phone)
    assert "error" not in revealed, revealed
    span_ms = frame_interval_ms * max(0, frame_count - 1)
    session = sessions.SESSIONS[session_id]
    session["action_revealed_at"][index] -= span_ms + 100.0
    return {
        "attempt_number": revealed["attempt"],
        "reveal_received_monotonic_ms": reveal_monotonic_ms,
        "monotonic_timestamps": [
            reveal_monotonic_ms + frame_interval_ms * position
            for position in range(frame_count)
        ],
    }


def stub_mediapipe(monkeypatch, landmarks_fn):
    """Both MediaPipe entry points from one landmarks stub: a face count of
    1 whenever it returns landmarks, else 0."""
    import cv_engine

    monkeypatch.setattr(cv_engine, "extract_landmarks", landmarks_fn)

    def with_count(frame):
        landmarks = landmarks_fn(frame)
        return landmarks, (0 if landmarks is None else 1)

    monkeypatch.setattr(cv_engine, "extract_landmarks_with_face_count", with_count)


def stub_encoder(monkeypatch, encode_fn):
    """dlib stub for both encoder paths; the known-box one ignores the box."""
    import ml_signals

    monkeypatch.setattr(ml_signals, "compute_encoding", encode_fn)
    monkeypatch.setattr(
        ml_signals, "compute_encoding_at", lambda frame, _box: encode_fn(frame),
    )
