# STUB — owned by Section 3, returns placeholder data so the backend runs
# standalone. Do not implement real CV/ML here.
#
# Real version (Section 3) will compute actual 128-d face-recognition
# encodings for compute_encoding() and run the real anomaly-detection
# ensemble (face match / GenConViT / geometry) for score_frame(). The
# backend must import ONLY the two functions below — it never touches
# face_recognition, dlib, or any model directly.

ENCODING_DIM = 128
_FIXED_ENCODING_VALUE = 0.1


def compute_encoding(frame_bgr):
    """STUB. Real version = 128-d face encoding.

    Returns a fixed 128-float vector so identity-consistency checks
    (distance between encodings) always pass against themselves.
    """
    return [_FIXED_ENCODING_VALUE] * ENCODING_DIM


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
