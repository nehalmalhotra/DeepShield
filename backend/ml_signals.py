# ML signals for the backend. The backend imports ONLY the public functions
# below; it never touches face_recognition, dlib, or any model directly.
#
#   compute_encoding()  -- dlib 128-d face embedding (face_recognition).
#   score_frame()       -- face match against the enrolled baseline: dlib
#                          distance mapped onto the escalation score scale.
#
# Face match is the ONLY signal. There is no deepfake detector here: a
# face-swap that reproduces the enrolled face's embedding would score as a
# match.

import threading
import time

import cv2
import numpy as np

import face_recognition

import escalation

ENCODING_DIM = 128

# Longest side of the image handed to dlib. Webcam frames are downscaled to
# this before detection: HOG cost grows with pixel count, and a face that
# fills a normal video-call frame is still well over 100 px at 480.
MAX_SIDE_PX = 480

# HOG upsampling passes. 1 = dlib's default; finds faces down to roughly
# 40 px at MAX_SIDE_PX, which matters for spotting a SECOND, smaller face
# behind the user. 0 is ~3-4x faster but only finds faces over ~80 px.
DETECT_UPSAMPLE = 1

# dlib's detector and DNN hold mutable working buffers, so two threadpool
# workers must not run them at the same time on the shared model objects.
_DLIB_LOCK = threading.Lock()


def _to_rgb_for_dlib(frame_bgr):
    """BGR uint8 HxWx3 -> downscaled, contiguous RGB uint8, or None if the
    input is not a usable colour image."""
    if not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        return None
    if frame_bgr.dtype != np.uint8 or frame_bgr.size == 0:
        return None

    h, w = frame_bgr.shape[:2]
    scale = MAX_SIDE_PX / max(h, w)
    if scale < 1.0:
        frame_bgr = cv2.resize(
            frame_bgr, (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))


def encode_face(frame_bgr):
    """Detect faces and embed the single face in `frame_bgr`.

    Returns {"encoding": list[128 float] | None, "face_count": int,
    "elapsed_ms": float}. encoding is None unless EXACTLY one face is found:
    no face means nothing to verify, and a second face in frame is itself
    suspicious (someone else present, or a screen showing another face).
    face_count is 0 for an input that is not a usable image.
    """
    start = time.perf_counter()
    rgb = _to_rgb_for_dlib(frame_bgr)
    if rgb is None:
        return {"encoding": None, "face_count": 0,
                "elapsed_ms": (time.perf_counter() - start) * 1000}

    with _DLIB_LOCK:
        locations = face_recognition.face_locations(
            rgb, number_of_times_to_upsample=DETECT_UPSAMPLE, model="hog",
        )
        encoding = None
        if len(locations) == 1:
            # Pass the box we already found so dlib doesn't detect twice.
            encs = face_recognition.face_encodings(
                rgb, known_face_locations=locations, num_jitters=1,
            )
            if encs:
                # Plain floats: numpy arrays aren't BSON/JSON serialisable.
                encoding = [float(x) for x in encs[0]]

    return {"encoding": encoding, "face_count": len(locations),
            "elapsed_ms": (time.perf_counter() - start) * 1000}


def compute_encoding(frame_bgr):
    """128-d dlib face encoding of the one face in frame, or None when there
    is no face, more than one face, or the frame isn't a usable image."""
    return encode_face(frame_bgr)["encoding"]


def distance_to_score(distance):
    """dlib face distance -> 0..1 score on the escalation scale.

    Linear through (MATCH_DISTANCE, HIGH_THRESHOLD) and (MISMATCH_DISTANCE,
    LOW_THRESHOLD), clipped to 0..1 and rounded to 4 places. So:
        distance <= MATCH_DISTANCE (0.50)     -> score >= 0.85  (green band)
        distance  > MISMATCH_DISTANCE (0.60)  -> score  < 0.60  (red band)
    """
    slope = (escalation.HIGH_THRESHOLD - escalation.LOW_THRESHOLD) / (
        escalation.MISMATCH_DISTANCE - escalation.MATCH_DISTANCE
    )
    score = escalation.HIGH_THRESHOLD + (escalation.MATCH_DISTANCE - distance) * slope
    return round(min(1.0, max(0.0, score)), 4)


def _usable_baseline(baseline):
    if baseline is None:
        return None
    try:
        vec = np.asarray(baseline, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if vec.shape != (ENCODING_DIM,) or not np.all(np.isfinite(vec)):
        return None
    return vec


def _result(score, reason, distance=None, face_count=None, elapsed_ms=0.0):
    return {
        "score": score,
        "signals": {
            "face_match": score,
            "face_distance": None if distance is None else round(float(distance), 4),
            "face_count": face_count,
            "reason": reason,
        },
        "elapsed_ms": elapsed_ms,
    }


def score_frame(frame_bgr, baseline=None):
    """Score one frame against the user's enrolled face encoding.

    Returns {"score": float | None, "signals": {...}, "elapsed_ms": float}.
    signals.reason says which case applied, checked in this order:

      bad_frame       frame is None / not a BGR uint8 image. score None.
      no_baseline     baseline missing or not a 128-d vector. score None.
                      dlib is not run.
      no_face         no face detected. score None.
      multiple_faces  more than one face detected. score None.
      match           exactly one face: score = distance_to_score(distance
                      to baseline); face_match = score.

    "match" means a face was compared, not that it matched; the score says
    how well. Interpreting the reasons (how long no face may last, whether a
    missing baseline fails closed) is escalation.classify()'s job.

    elapsed_ms is the wall time spent inside this function (frame checks,
    detection, embedding, distance); frame decoding is not included.
    """
    start = time.perf_counter()
    result = _score_frame(frame_bgr, baseline)
    result["elapsed_ms"] = (time.perf_counter() - start) * 1000
    return result


def _score_frame(frame_bgr, baseline):
    if _to_rgb_for_dlib(frame_bgr) is None:
        return _result(None, escalation.REASON_BAD_FRAME, face_count=0)

    base = _usable_baseline(baseline)
    if base is None:
        return _result(None, escalation.REASON_NO_BASELINE)

    enc = encode_face(frame_bgr)
    count = enc["face_count"]
    if count > 1:
        return _result(None, escalation.REASON_MULTIPLE_FACES, face_count=count,
                       elapsed_ms=enc["elapsed_ms"])
    if enc["encoding"] is None:
        # No face, or dlib found a box but could not embed it.
        return _result(None, escalation.REASON_NO_FACE, face_count=count,
                       elapsed_ms=enc["elapsed_ms"])

    distance = float(np.linalg.norm(np.asarray(enc["encoding"]) - base))
    return _result(distance_to_score(distance), "match", distance=distance,
                   face_count=1, elapsed_ms=enc["elapsed_ms"])
