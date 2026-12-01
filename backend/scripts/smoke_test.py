"""Manual smoke test for the Section 1 backend, run against a live server.

Exercises the full happy path against the stub CV/ML modules:

    send-otp -> verify-otp -> challenge -> reveal -> verify-prompt (x N)
    -> gaze-challenge -> (gaze-reveal -> gaze-verify) x 2
    -> join-verify -> open /call/monitor and print a few status messages

NOTE on the gaze step: /call/join-verify now requires a passed 2-dot gaze
session (see cv_engine.estimate_gaze / check_gaze_at_target). The dummy
frames this script sends are "accepted" in the sense that extract_landmarks()
finds a face in them (the stub is content-independent, keyed only off frame
size) — but the stub currently emits only 468 landmarks, not the 478
(indices 468-477 = iris) estimate_gaze() needs, so it always reads a
neutral (0,0) gaze and check_gaze_at_target() can never see the "moved
toward the target" it requires. That's a real, documented limitation of the
CV stub (see cv_engine.py), not a bug in this script: it means gaze-verify
is currently EXPECTED to report ok=False for both dots, and join-verify is
therefore expected to correctly reject with "gaze_check_failed" — proving
the gate fails closed. Once Section 2 wires up real MediaPipe iris
landmarks, this same script will start seeing gaze-verify (and then
join-verify) succeed, with no changes needed here.

Usage:
    # in one terminal
    cd backend && uvicorn api.main:app --reload

    # in another terminal
    cd backend && python scripts/smoke_test.py

Env vars:
    BASE_URL   default http://127.0.0.1:8000
    WS_URL     default derived from BASE_URL (http->ws, https->wss)
"""
import asyncio
import base64
import json
import os
import sys

import cv2
import httpx
import numpy as np
import websockets

BASE_URL = os.getenv("BASE_URL", "http://127.0.0.1:8000")
WS_URL = os.getenv("WS_URL", BASE_URL.replace("http://", "ws://").replace("https://", "wss://"))
PHONE = "9999000011"
NAME = "Smoke Test User"


def make_dummy_frame_b64():
    """A tiny in-memory PNG, base64-encoded, no camera involved."""
    img = np.full((64, 64, 3), 128, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("failed to encode dummy frame")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def step(label):
    print(f"\n=== {label} ===")


def main():
    frame = make_dummy_frame_b64()
    frames = [frame] * 8
    timestamps = [i * 150 for i in range(8)]

    with httpx.Client(base_url=BASE_URL, timeout=10.0) as client:
        step("POST /auth/send-otp")
        r = client.post("/auth/send-otp", json={"phone": PHONE, "name": NAME})
        r.raise_for_status()
        body = r.json()
        print(body)
        dev_otp = body.get("dev_otp")
        assert dev_otp, "expected dev_otp in response (run server with APP_ENV=development)"

        step("POST /auth/verify-otp")
        r = client.post("/auth/verify-otp", json={"phone": PHONE, "otp": dev_otp})
        r.raise_for_status()
        body = r.json()
        print(body)
        assert body["ok"], "OTP verification failed"
        token = body["token"]
        headers = {"Authorization": f"Bearer {token}"}

        step("GET /enroll/challenge")
        r = client.get("/enroll/challenge", headers=headers)
        r.raise_for_status()
        body = r.json()
        print(body)
        session_id = body["session_id"]
        prompts = body["prompts"]

        for i, prompt in enumerate(prompts):
            step(f"GET /enroll/reveal (index={i})")
            r = client.get("/enroll/reveal", params={"session_id": session_id, "index": i}, headers=headers)
            r.raise_for_status()
            reveal_body = r.json()
            print(reveal_body)

            step(f"POST /enroll/verify-prompt (index={i}, {prompt['instruction']!r})")
            r = client.post("/enroll/verify-prompt", headers=headers, json={
                "session_id": session_id,
                "prompt_index": i,
                "frames": frames,
                "timestamps": timestamps,
                "monitor_frames": frames,
                "monitor_timestamps": timestamps,
                "reveal_shown_at": reveal_body.get("revealed_at"),
            })
            r.raise_for_status()
            print(r.json())

        step("GET /enroll/gaze-challenge (dot_count=2)")
        r = client.get("/enroll/gaze-challenge", params={"dot_count": 2}, headers=headers)
        r.raise_for_status()
        body = r.json()
        print(body)
        gaze_session_id = body["session_id"]
        gaze_dot_count = body["dot_count"]
        assert gaze_dot_count == 2, f"expected 2 dots, got {gaze_dot_count}"

        gaze_all_passed = True
        for i in range(gaze_dot_count):
            step(f"GET /enroll/gaze-reveal (index={i})")
            r = client.get("/enroll/gaze-reveal", params={"session_id": gaze_session_id, "index": i}, headers=headers)
            r.raise_for_status()
            gaze_reveal_body = r.json()
            print(gaze_reveal_body)

            step(f"POST /enroll/gaze-verify (index={i}, target=({gaze_reveal_body['x']}, {gaze_reveal_body['y']}))")
            # The server requires a capture timed after its reveal, with the
            # target appearing after the fixation frames (client clock = ms).
            gaze_timestamps = [gaze_reveal_body["revealed_at"] + 10 + 150 * k
                               for k in range(len(frames))]
            r = client.post("/enroll/gaze-verify", headers=headers, json={
                "session_id": gaze_session_id,
                "index": i,
                "frames": frames,
                "timestamps": gaze_timestamps,
                "target_shown_at": gaze_timestamps[2] - 30,
            })
            r.raise_for_status()
            gaze_verify_body = r.json()
            print(gaze_verify_body)
            gaze_all_passed = gaze_all_passed and bool(gaze_verify_body.get("ok"))

        if gaze_all_passed:
            print("\n  gaze step: all dots passed")
        else:
            print(
                "\n  gaze step: not all dots passed (EXPECTED under the current "
                "cv_engine stub — see module docstring). join-verify below should "
                "correctly reject with 'gaze_check_failed'."
            )

        step("POST /call/join-verify")
        r = client.post("/call/join-verify", headers=headers, json={
            "frames": [frame],
            "gaze_session_id": gaze_session_id,
        })
        r.raise_for_status()
        body = r.json()
        print(body)

        if gaze_all_passed:
            assert body["ok"], "join-verify failed even though the gaze step passed"
            call_token = body["call_token"]
        else:
            assert body["ok"] is False and body["detail"] == "gaze_check_failed", (
                "expected join-verify to reject with gaze_check_failed when the gaze "
                "step didn't pass, got: " + repr(body)
            )
            print(
                "\nSMOKE TEST PASSED (gaze gate correctly rejected join-verify; "
                "skipping /call/monitor since no call_token was issued)"
            )
            return

    step("WS /call/monitor")
    asyncio.run(_run_monitor_ws(call_token, frame))

    print("\nSMOKE TEST PASSED")


async def _run_monitor_ws(call_token, frame, num_frames=3):
    uri = f"{WS_URL}/call/monitor?token={call_token}"
    async with websockets.connect(uri) as ws:
        for i in range(num_frames):
            await ws.send(json.dumps({"type": "frame", "frame": frame}))
            reply = json.loads(await ws.recv())
            print(f"  status[{i}]:", reply)


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print(f"\nSMOKE TEST FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
    except httpx.HTTPStatusError as exc:
        print(f"\nSMOKE TEST FAILED: {exc} — body: {exc.response.text}", file=sys.stderr)
        sys.exit(1)
