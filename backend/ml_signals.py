"""ML/CV integration points used by the backend."""

from api.face_utils import ENCODING_DIM, get_face_encoding, get_face_encoding_at


def compute_encoding(frame_bgr):
    """Return one real 128-dimensional encoding for an OpenCV BGR frame.

    Raises FaceEncodingError when the frame is invalid or does not contain
    exactly one face; callers must not substitute a fallback embedding.
    """
    return get_face_encoding(frame_bgr)


def compute_encoding_at(frame_bgr, face_location):
    """Encoding of the one face at a known (top, right, bottom, left) box,
    without running a face detector. See face_utils.get_face_encoding_at."""
    return get_face_encoding_at(frame_bgr, face_location)


def score_frame(frame_bgr, baseline=None):
    """Report that visual deepfake scoring is not implemented."""
    return {
        "status": "not_implemented",
        "score": None,
        "signals": None,
        "state": "unavailable",
    }
