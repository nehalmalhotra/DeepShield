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


# dlib aligns every face to a 150 x 150 chip before its ResNet, so a source
# face wider than this only costs resize/predictor time, never accuracy.
MIN_ENCODING_FACE_WIDTH_PX = 150

# get_face_encoding_at() settings: the 5-point "small" landmark model and a
# single pass. Named so FACE_TEMPLATE_PROVENANCE below states what is used.
ENCODING_LANDMARK_MODEL = "small"
ENCODING_NUM_JITTERS = 1

# Stored with every new face template (user["face_encoding_provenance"]) so
# a later comparison knows how the template was made instead of inferring it
# from the verification date. Bump "version" whenever anything here changes
# meaning (a different encoder, box source, landmark model or jitter count):
# templates from different versions are not directly comparable.
FACE_TEMPLATE_PROVENANCE = {
    "version": 1,
    "encoder": "dlib_resnet_128d",           # face_recognition.face_encodings
    "box_source": "mediapipe_face_mesh",     # cv_engine.face_box() of Face Mesh
    "landmark_model": f"dlib_5_point_{ENCODING_LANDMARK_MODEL}",
    "num_jitters": ENCODING_NUM_JITTERS,
}


def get_face_encoding_at(image_bgr, face_location):
    """Encode the face at a known (top, right, bottom, left) pixel box.

    Skips dlib's HOG detector: the caller already found exactly one face
    (MediaPipe Face Mesh) and passes its box. The image is downscaled to the
    smallest size that keeps the box at least MIN_ENCODING_FACE_WIDTH_PX
    wide. One pass (num_jitters=1, face_recognition's documented default:
    more jitters resample the chip N times for a small accuracy gain at N
    times the cost), 5-point "small" landmark model, as get_face_encoding().
    """
    if not isinstance(image_bgr, np.ndarray) or (
        image_bgr.ndim != 3
        or image_bgr.shape[0] == 0
        or image_bgr.shape[1] == 0
        or image_bgr.shape[2] != 3
        or image_bgr.dtype != np.uint8
    ):
        raise FaceEncodingError("invalid_frame")
    try:
        top, right, bottom, left = (int(value) for value in face_location)
    except (TypeError, ValueError) as exc:
        raise FaceEncodingError("invalid_face_location") from exc
    height, width = image_bgr.shape[:2]
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise FaceEncodingError("invalid_face_location")

    scale = min(1.0, MIN_ENCODING_FACE_WIDTH_PX / (right - left))
    if scale < 1.0:
        image_bgr = cv2.resize(
            image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA,
        )
        top, right, bottom, left = (
            int(round(value * scale)) for value in (top, right, bottom, left)
        )

    try:
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    except cv2.error as exc:
        raise FaceEncodingError("invalid_frame") from exc
    try:
        with _FACE_ENCODING_LOCK:
            encodings = face_recognition.face_encodings(
                image_rgb,
                known_face_locations=[(top, right, bottom, left)],
                num_jitters=ENCODING_NUM_JITTERS,
                model=ENCODING_LANDMARK_MODEL,
            )
    except (TypeError, ValueError, RuntimeError) as exc:
        raise FaceEncodingError("face_encoding_generation_failed") from exc
    if len(encodings) != 1:
        raise FaceEncodingError("face_encoding_generation_failed")
    return validate_face_encoding(encodings[0])
