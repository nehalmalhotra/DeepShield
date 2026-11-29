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
