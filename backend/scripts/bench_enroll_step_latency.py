"""Measure the server time of one enrollment action step ("Checking…").

Runs /enroll/verify-prompt's handler in-process with REAL dlib on a fixed
640x480 frame. Stubbed identically for every code version: frame decoding,
MediaPipe (one face with a fixed 220 px box; both landmark functions), the
liveness rule (passes) and the user database (first enrollment, no stored
face). dlib's detector cannot find a face in a synthetic frame, so for code
that still runs it, the real detector runs for its cost and then returns the
fixed box. Encoding cost does not depend on image content.

Usage (from backend/):
  python scripts/bench_enroll_step_latency.py [--frames 28] [--runs 3]
  python scripts/bench_enroll_step_latency.py --backend <checkout>/backend
"""
import argparse
import os
import statistics
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backend", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--frames", type=int, default=28,
                        help="frames in the step (4 s window at ~7 fps = 28)")
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()

    os.environ.update({
        "APP_ENV": "development",
        "MONGO_URI": "disabled-for-tests",
        "MONGO_ALLOW_IN_MEMORY_FALLBACK": "true",
        "DEEPSHIELD_VERIFICATION_CSV": "false",
        "LIVENESS_TEST_MODE": "false",
    })
    sys.path.insert(0, args.backend)
    os.chdir(args.backend)

    import logging
    from datetime import datetime, timezone

    import dlib
    import face_recognition.api as fr_api
    import numpy as np

    import api.main as main
    import cv_engine
    import sessions

    for name in ("deepshield", "deepshield.liveness_action", "deepshield.enrollment"):
        for handler in logging.getLogger(name).handlers:
            handler.setLevel(logging.WARNING)

    frame = (np.random.default_rng(0).random((480, 640, 3)) * 255).astype(np.uint8)
    top, right, bottom, left = 130, 430, 350, 210
    landmarks = [
        cv_engine.Point(left / 640, top / 480, 0.0),
        cv_engine.Point(right / 640, bottom / 480, 0.0),
    ] + [cv_engine.Point(0.5, 0.5, 0.0)] * 476

    real_detector = fr_api.face_detector
    detector_calls = []

    def detector_with_fixed_box(image, upsample=1):
        real_detector(image, upsample)
        detector_calls.append(1)
        return dlib.rectangles([dlib.rectangle(left, top, right, bottom)])

    fr_api.face_detector = detector_with_fixed_box
    counter = iter(range(10**9))

    def decode(_data):
        # A different frame per call (frame-hash dedupe), same face content.
        copy = frame.copy()
        copy[0, 0, 0] = next(counter) % 256
        copy[0, 1, 0] = (next(counter) // 256) % 256
        return copy

    main._decode_frame = decode
    main.cv_engine.extract_landmarks = lambda _frame: landmarks
    main.cv_engine.extract_landmarks_with_face_count = lambda _frame: (landmarks, 1)
    main.cv_engine.validate_prompt = lambda *_a, **_k: True
    main._compute_reaction_ms = lambda *_a, **_k: None

    class Users:
        def find_one(self, query):
            return {"phone": query.get("phone"), "name": "Bench", "member_id": "bench"}

        def update_one(self, *_a, **_k):
            return None

        def insert_one(self, *_a, **_k):
            return None

    main.users_collection = Users()

    timings = []
    for run in range(args.runs):
        phone = f"79100000{run:02d}"
        session_id, session = sessions.create_session(phone=phone, prompt_count=3)
        session["prompts"] = ["blink_smile", "smile_nod", "blink_nod"]
        session["participant_id"] = "bench"
        session["enrollment_consent"] = {
            "version": main.ENROLLMENT_CONSENT_VERSION,
            "consented_at": datetime.now(timezone.utc),
        }
        revealed = main._do_reveal(session_id, 0, phone)
        span = 140.0 * (args.frames - 1)
        session["action_revealed_at"][0] -= span + 100
        started = time.perf_counter()
        result = main._do_verify_prompt(
            phone, session_id, 0, [f"f{n}" for n in range(args.frames)],
            [], [], [], None,
            monotonic_timestamps=[1000.0 + 140.0 * n for n in range(args.frames)],
            attempt_number=revealed["attempt"],
            reveal_received_monotonic_ms=1000.0,
        )
        timings.append(time.perf_counter() - started)
        assert result.get("ok"), result
        sessions.SESSIONS.pop(session_id, None)

    print(f"code: {args.backend}")
    print(f"  verify-prompt step, {args.frames} frames: median "
          f"{statistics.median(timings) * 1000:.0f} ms over {args.runs} runs "
          f"(min {min(timings) * 1000:.0f}, max {max(timings) * 1000:.0f})")
    print(f"  dlib detector calls per step: {len(detector_calls) // args.runs}")


if __name__ == "__main__":
    main()
