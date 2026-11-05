# ML signals for the backend. The backend imports ONLY the public functions
# below; it never touches face_recognition, dlib, or any model directly.
#
#   compute_encoding()  -- REAL: dlib 128-d face embedding (face_recognition).
#   score_frame()       -- face_match REAL from Task 3 onward; genconvit and
#                          geometry remain PLACEHOLDERS owned by Section 3.

import threading
import time

import cv2
import numpy as np

import face_recognition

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


def score_frame(frame_bgr, baseline=None):
    """STILL A STUB until Task 3 (face_match) -- ignores the frame and
    returns a fixed "green" result."""
    return {
        "score": 0.95,
        "signals": {
            "face_match": 0.96,
            "genconvit": 0.94,
            "geometry": 0.93,
        },
        "state": "green",
    }
