"""ML/CV integration points used by the backend."""

from api.face_utils import ENCODING_DIM, get_face_encoding


def compute_encoding(frame_bgr):
    """Return one real 128-dimensional encoding for an OpenCV BGR frame.

    Raises FaceEncodingError when the frame is invalid or does not contain
    exactly one face; callers must not substitute a fallback embedding.
    """
    return get_face_encoding(frame_bgr)


def score_frame(frame_bgr, baseline=None):
    """STUB. Real version scores a frame against the enrolled baseline
    using face-match, GenConViT, and geometry signals.

    Returns a fixed high-confidence "green" score so the escalation state
    machine and monitoring pipeline can be exercised end-to-end.
    """
    return {
        "score": 0.95,
        "signals": {
            "face_match": 0.96,
            "genconvit": 0.94,
            "geometry": 0.93,
        },
        "state": "green",
    }
