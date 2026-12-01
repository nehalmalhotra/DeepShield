"""Measure the server-side latency of a 3-dot gaze challenge + join-verify.

Drives the real /enroll/gaze-* and /call/join-verify endpoints in-process
with REAL dlib (face detection where the code under test runs it, encoding
always). Only these are stubbed, identically for every code version:
frame decoding (one fixed 640x480 frame), MediaPipe (one face with a fixed
220 px box), the gaze decision (always passes) and the user database.
dlib's detector cannot find a face in a synthetic frame, so for code that
still runs it, the real detector is run for its cost and then the fixed box
is returned. Encoding cost does not depend on image content (dlib always
encodes a 150x150 aligned chip), so the timings carry over to real faces.

Between dots it sleeps like the real client: 1.2 s "Tracked!" pause, a
Ready click, and the 1.5 s dot window (default 3.2 s in total), then 1.2 s
before join-verify, so background work can overlap as it would live.

Usage (from backend/):
  python scripts/bench_join_latency.py
  python scripts/bench_join_latency.py --backend <checkout>/backend   # other code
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
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--user-gap", type=float, default=3.2,
                        help="seconds between one dot's verify and the next")
    parser.add_argument("--join-gap", type=float, default=1.2,
                        help="seconds between the last dot's verify and join")
    parser.add_argument("--step-frames", type=int, default=11)
    parser.add_argument("--join-frames", type=int, default=5)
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

    import numpy as np
    import dlib
    import face_recognition.api as fr_api
    from fastapi.testclient import TestClient

    import api.main as main
    import cv_engine
    from auth_jwt import issue_token

    # Keep the gaze logger at INFO (to read background check durations) but
    # silence its stderr output.
    import re
    identity_ms = []

    class Capture(logging.Handler):
        def emit(self, record):
            match = re.search(r"GAZE_IDENTITY .* duration_ms=(\d+)", record.getMessage())
            if match:
                identity_ms.append(int(match.group(1)))

    gaze_logger = logging.getLogger("deepshield.gaze")
    for handler in gaze_logger.handlers:
        handler.setLevel(logging.WARNING)
    gaze_logger.addHandler(Capture())

    frame = (np.random.default_rng(0).random((480, 640, 3)) * 255).astype(np.uint8)
    top, right, bottom, left = 130, 430, 350, 210
    landmarks = [
        cv_engine.Point(left / 640, top / 480, 0.0),
        cv_engine.Point(right / 640, bottom / 480, 0.0),
    ] + [cv_engine.Point(0.5, 0.5, 0.0)] * 476

    real_detector = fr_api.face_detector
    detector_calls = []

    def detector_with_fixed_box(image, upsample=1):
        real_detector(image, upsample)            # pay the real cost
        detector_calls.append(image.shape)
        return dlib.rectangles([dlib.rectangle(left, top, right, bottom)])

    fr_api.face_detector = detector_with_fixed_box
    main._decode_frame = lambda _data: frame.copy()
    main.cv_engine.extract_landmarks_with_face_count = lambda _frame: (landmarks, 1)
    main.cv_engine.gaze_check_detail = lambda *_a, **_k: {
        "passed": True, "baseline": (0.0, 0.0), "dx": 0.12, "dy": 0.0,
        "x_required": True, "y_required": False, "reason": "pass",
    }

    new_path = hasattr(main.ml_signals, "compute_encoding_at")
    enrolled = (
        main.ml_signals.compute_encoding_at(frame, (top, right, bottom, left))
        if new_path else main.ml_signals.compute_encoding(frame)
    )

    class Users:
        def __init__(self):
            self.docs = {}

        def find_one(self, query):
            return self.docs.get(query.get("phone"))

        def update_one(self, query, update):
            doc = self.find_one(query)
            if doc is not None:
                doc.update(update.get("$set", {}))

    from datetime import datetime, timezone
    users = Users()
    main.users_collection = users
    client = TestClient(main.app)

    results = []
    for run in range(args.runs):
        phone = f"79000000{run:02d}"
        now = datetime.now(timezone.utc)
        users.docs[phone] = {
            "phone": phone, "name": "Bench", "face_encoding": list(enrolled),
            "identity_verification": {"status": "verified", "checks_passed": 3,
                                      "checks_required": 3, "verified_at": now},
            "enrollment_consent": {"version": main.ENROLLMENT_CONSENT_VERSION,
                                   "consented_at": now},
        }
        headers = {"Authorization": f"Bearer {issue_token(phone)}"}
        session_id = client.get("/enroll/gaze-challenge", params={"dot_count": 3},
                                headers=headers).json()["session_id"]
        dots = []
        for index in range(3):
            revealed_at = client.get(
                "/enroll/gaze-reveal",
                params={"session_id": session_id, "index": index}, headers=headers,
            ).json()["revealed_at"]
            stamps = [revealed_at + 5 + 20 * k for k in range(args.step_frames)]
            started = time.perf_counter()
            body = client.post("/enroll/gaze-verify", headers=headers, json={
                "session_id": session_id, "index": index,
                "frames": ["f"] * args.step_frames, "timestamps": stamps,
                "target_shown_at": stamps[min(2, len(stamps) - 1)],
            }).json()
            dots.append(time.perf_counter() - started)
            assert body["ok"], body
            time.sleep(args.user_gap if index < 2 else args.join_gap)
        started = time.perf_counter()
        joined = client.post("/call/join-verify", headers=headers, json={
            "gaze_session_id": session_id, "frames": ["f"] * args.join_frames,
        }).json()
        join_seconds = time.perf_counter() - started
        assert joined.get("ok"), joined
        results.append((dots, join_seconds))

    def ms(values):
        return f"{statistics.median(values) * 1000:7.0f} ms"

    label = "new (known box, background)" if new_path else "old (HOG detect, inline)"
    print(f"code: {args.backend} [{label}]  runs={args.runs}")
    for index in range(3):
        print(f"  dot {index + 1} gaze-verify response      {ms([r[0][index] for r in results])}")
    print(f"  join-verify response              {ms([r[1] for r in results])}")
    totals = [sum(r[0]) + r[1] for r in results]
    print(f"  server wait in a 3-dot join       {ms(totals)}"
          "  (sum of the 3 verifies + join; user time excluded)")
    print(f"  dlib detector calls per run       {len(detector_calls) // args.runs}")
    if identity_ms:
        print(f"  background face check per dot     {statistics.median(identity_ms):7.0f} ms"
              "  (3 dlib encodes, overlapped with the next dot)")


if __name__ == "__main__":
    main()
