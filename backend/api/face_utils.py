"""Face-encoding helpers shared by the backend."""

import threading

import cv2
import face_recognition
import numpy as np

ENCODING_DIM = 128
# dlib's native face detector must not run concurrently in request threads.
_FACE_ENCODING_LOCK = threading.Lock()


class FaceEncodingError(ValueError):
    """Raised when a frame cannot produce exactly one valid face encoding."""


def validate_face_encoding(encoding):
    """Return a finite 128-dimensional encoding as plain Python floats."""
    try:
        values = np.asarray(encoding, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise FaceEncodingError("invalid_face_encoding") from exc

    if values.shape != (ENCODING_DIM,):
        raise FaceEncodingError("invalid_face_encoding_dimensions")
    if not np.isfinite(values).all():
        raise FaceEncodingError("face_encoding_contains_non_finite_values")

    return values.tolist()


def get_face_encoding(image_bgr):
    """Generate one face encoding from an OpenCV BGR image.

    Invalid images, frames with zero or multiple faces, and invalid model
    outputs are rejected rather than being represented by a fallback vector.
    """
    if not isinstance(image_bgr, np.ndarray):
        raise FaceEncodingError("invalid_frame")
    if (
        image_bgr.ndim != 3
        or image_bgr.shape[0] == 0
        or image_bgr.shape[1] == 0
        or image_bgr.shape[2] != 3
        or image_bgr.dtype != np.uint8
    ):
        raise FaceEncodingError("invalid_frame")

    try:
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    except cv2.error as exc:
        raise FaceEncodingError("invalid_frame") from exc

    try:
        with _FACE_ENCODING_LOCK:
            encodings = face_recognition.face_encodings(image_rgb)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise FaceEncodingError("face_encoding_generation_failed") from exc

    if not encodings:
        raise FaceEncodingError("no_face_detected")
    if len(encodings) != 1:
        raise FaceEncodingError("multiple_faces_detected")

    return validate_face_encoding(encodings[0])
