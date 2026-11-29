"""ML/CV integration points used by the backend."""

import logging
import multiprocessing
import os
import threading
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

from api.face_utils import ENCODING_DIM, get_face_encoding, get_face_encoding_at

logger = logging.getLogger(__name__)

# dlib's encoder holds the GIL for its whole run (~1-3 s per face on a slow
# CPU). In-process, that froze every other request thread, including the
# 1/s enrollment heartbeats, whose arrival times then looked like camera
# gaps. The known-box encoder therefore runs in one worker process.
# DEEPSHIELD_DLIB_SUBPROCESS=false keeps it in-process (tests, debugging).
_POOL = None
_POOL_LOCK = threading.Lock()


def dlib_subprocess_enabled():
    return os.getenv("DEEPSHIELD_DLIB_SUBPROCESS", "true").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _warm_worker():
    """Worker initializer: load dlib's models before the first real request."""
    import face_recognition  # noqa: F401  (import loads the models)


def _encoder_pool():
    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            _POOL = ProcessPoolExecutor(
                max_workers=1,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_warm_worker,
            )
        return _POOL


def _reset_encoder_pool():
    global _POOL
    with _POOL_LOCK:
        pool, _POOL = _POOL, None
    if pool is not None:
        pool.shutdown(wait=False, cancel_futures=True)


def warm_up():
    """Start the encoder process in the background (app startup)."""
    if dlib_subprocess_enabled():
        _encoder_pool().submit(int)


def shutdown():
    _reset_encoder_pool()


def compute_encoding(frame_bgr):
    """Return one real 128-dimensional encoding for an OpenCV BGR frame.

    Raises FaceEncodingError when the frame is invalid or does not contain
    exactly one face; callers must not substitute a fallback embedding.
    """
    return get_face_encoding(frame_bgr)


def compute_encoding_at(frame_bgr, face_location):
    """Encoding of the one face at a known (top, right, bottom, left) box,
    without running a face detector. See face_utils.get_face_encoding_at.
    Runs in the encoder process (see above); FaceEncodingError propagates."""
    if not dlib_subprocess_enabled():
        return get_face_encoding_at(frame_bgr, face_location)
    try:
        return _encoder_pool().submit(
            get_face_encoding_at, frame_bgr, face_location,
        ).result()
    except BrokenProcessPool:
        logger.exception("dlib encoder process died; restarting it.")
        _reset_encoder_pool()
        return _encoder_pool().submit(
            get_face_encoding_at, frame_bgr, face_location,
        ).result()


def score_frame(frame_bgr, baseline=None):
    """Report that visual deepfake scoring is not implemented."""
    return {
        "status": "not_implemented",
        "score": None,
        "signals": None,
        "state": "unavailable",
    }
