"""Shared test helpers. No real faces anywhere: the dlib encoder is mocked.

FRAME is a real, decodable JPEG data URL (a flat grey 8x8 image), so frames
survive _decode_frame and reach ml_signals; what dlib "sees" in it is
whatever patch_encoder() says.
"""
import base64

import cv2
import numpy as np

import escalation
import ml_signals

_ok, _jpeg = cv2.imencode(".jpg", np.full((8, 8, 3), 128, dtype=np.uint8))
FRAME = "data:image/jpeg;base64," + base64.b64encode(_jpeg.tobytes()).decode()

BASELINE = [0.1] * 128


def encoding_at_distance(distance, baseline=BASELINE):
    """A 128-d vector exactly `distance` (Euclidean) from `baseline`."""
    vec = list(baseline)
    vec[0] += distance
    return vec


def patch_encoder(monkeypatch, encoding=BASELINE, face_count=1):
    """Make ml_signals.encode_face report `face_count` faces and, for one
    face, `encoding`. Pass a callable for `encoding` to vary it per call."""
    def fake(frame_bgr):
        enc = encoding() if callable(encoding) else encoding
        return {
            "encoding": list(enc) if face_count == 1 and enc is not None else None,
            "face_count": face_count,
            "elapsed_ms": 0.0,
        }
    monkeypatch.setattr(ml_signals, "encode_face", fake)


def send_debug_frames(websocket, score, count=escalation.TRIGGER_COUNT):
    """Send `count` debug-scored frames one at a time (each answered before
    the next is sent, so none is dropped). Returns the status replies; a
    `challenge` that follows a status is NOT consumed."""
    replies = []
    for _ in range(count):
        websocket.send_json({"type": "frame", "frame": "", "debug_score": score})
        status = websocket.receive_json()
        assert status["type"] == "status", status
        replies.append(status)
        if status["state"] == escalation.RED:
            break
    return replies


def drive_to_yellow(websocket, score=0.7):
    """Enough doubtful frames to trip the window. Returns the challenge."""
    replies = send_debug_frames(websocket, score)
    assert [r["state"] for r in replies[:-1]] == ["green"] * (len(replies) - 1)
    assert replies[-1]["state"] == "yellow"
    challenge = websocket.receive_json()
    assert challenge["type"] == "challenge"
    return challenge


def drive_to_red(websocket, score=0.3):
    """Enough definite-mismatch frames to trip the window. Returns the red
    status (the socket is then closed 4403 by the server)."""
    replies = send_debug_frames(websocket, score)
    assert replies[-1]["state"] == "red"
    return replies[-1]
