import asyncio
import base64
import threading

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import api.main as main
import security_limits
from security_limits import (
    FrameProcessingBusy,
    RateLimitExceeded,
    RequestBodyLimitMiddleware,
    SlidingWindowRateLimiter,
    run_bounded_frame_work,
)
from test_support import VALID_JPEG_DATA_URL


def _data_url(image_bytes, mime="image/png"):
    return f"data:{mime};base64," + base64.b64encode(image_bytes).decode("ascii")


def test_decode_accepts_valid_jpeg_and_png():
    png_ok, png = cv2.imencode(".png", np.zeros((12, 14, 3), dtype=np.uint8))
    assert png_ok

    jpeg_frame = main._decode_frame(VALID_JPEG_DATA_URL)
    png_frame = main._decode_frame(_data_url(png.tobytes()))

    assert jpeg_frame.shape[:2] == (16, 16)
    assert png_frame.shape[:2] == (12, 14)


@pytest.mark.parametrize(
    "payload",
    ["", "not-base64", "data:image/jpeg;base64,!!!!", "data:image/gif;base64,AA=="],
)
def test_decode_rejects_malformed_or_unsupported_images(payload):
    assert main._decode_frame(payload) is None


def test_decode_rejects_encoded_payload_over_configured_byte_limit(monkeypatch):
    monkeypatch.setattr(main, "MAX_ENCODED_FRAME_BYTES", 8)

    assert main._decode_frame(VALID_JPEG_DATA_URL) is None


def test_decode_rejects_dimensions_before_opencv_decode(monkeypatch):
    png_header = (
        b"\x89PNG\r\n\x1a\n"
        + (13).to_bytes(4, "big")
        + b"IHDR"
        + (1921).to_bytes(4, "big")
        + (1).to_bytes(4, "big")
        + b"\x08\x02\x00\x00\x00"
    )
    monkeypatch.setattr(
        main.cv2,
        "imdecode",
        lambda *_args, **_kwargs: pytest.fail("oversized image was decoded"),
    )

    assert main._decode_frame(_data_url(png_header)) is None


def test_sliding_window_limiter_rejects_over_budget_and_expires_old_events():
    limiter = SlidingWindowRateLimiter(window_seconds=60)
    limiter.consume("participant-1", "frames", 2, 2, now=10)

    with pytest.raises(RateLimitExceeded):
        limiter.consume("participant-1", "frames", 1, 2, now=20)

    limiter.consume("participant-1", "frames", 1, 2, now=71)


def test_frame_processing_rejects_when_all_bounded_slots_are_busy(monkeypatch):
    slots = threading.BoundedSemaphore(1)
    monkeypatch.setattr(security_limits, "_frame_processing_slots", slots)
    assert slots.acquire(blocking=False)
    try:
        with pytest.raises(FrameProcessingBusy):
            asyncio.run(run_bounded_frame_work(lambda: None))
    finally:
        slots.release()


def test_cancelled_frame_request_keeps_slot_until_worker_finishes(monkeypatch):
    slots = threading.BoundedSemaphore(1)
    monkeypatch.setattr(security_limits, "_frame_processing_slots", slots)
    worker_started = threading.Event()
    finish_worker = threading.Event()

    def blocking_worker():
        worker_started.set()
        finish_worker.wait(timeout=2)

    async def exercise():
        task = asyncio.create_task(run_bounded_frame_work(blocking_worker))
        assert await asyncio.to_thread(worker_started.wait, 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        with pytest.raises(FrameProcessingBusy):
            await run_bounded_frame_work(lambda: None)

        finish_worker.set()
        for _ in range(100):
            if slots.acquire(blocking=False):
                slots.release()
                return
            await asyncio.sleep(0.01)
        pytest.fail("worker completion did not release its processing slot")

    try:
        asyncio.run(exercise())
    finally:
        finish_worker.set()


def test_http_body_middleware_rejects_chunked_oversize_body():
    app_called = False
    sent = []
    chunks = iter([
        {"type": "http.request", "body": b"1234", "more_body": True},
        {"type": "http.request", "body": b"5678", "more_body": False},
    ])

    async def app(_scope, _receive, _send):
        nonlocal app_called
        app_called = True

    async def receive():
        return next(chunks)

    async def send(message):
        sent.append(message)

    middleware = RequestBodyLimitMiddleware(app, max_body_bytes=6)
    asyncio.run(middleware({"type": "http", "headers": []}, receive, send))

    assert app_called is False
    assert sent[0]["status"] == 413


def test_websocket_rejects_oversized_json_message(monkeypatch):
    token = "oversized-message-test"
    main.CALL_TOKENS[token] = {
        "phone": "9000001234",
        "member_id": token,
        "created": main.time.time(),
    }
    monkeypatch.setattr(main, "MAX_WS_MESSAGE_BYTES", 32)
    client = TestClient(main.app)

    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect(f"/call/monitor?token={token}") as websocket:
            assert websocket.receive_json()["type"] == "status"
            websocket.send_text(" " * 64)
            websocket.receive_json()

    assert exc_info.value.code == 1009


def test_websocket_scores_malformed_frame_as_bad_frame():
    """Unlike deepshield-updates, a malformed image is NOT rejected before
    scoring: it reaches score_frame() as an undecodable frame and is reported
    as bad_frame, so it still counts toward the no-face -> yellow timer."""
    token = "malformed-frame-test"
    main.CALL_TOKENS[token] = {
        "phone": "9000001235",
        "member_id": token,
        "created": main.time.time(),
    }
    client = TestClient(main.app)

    with client.websocket_connect(f"/call/monitor?token={token}") as websocket:
        assert websocket.receive_json()["type"] == "status"
        websocket.send_json({"type": "frame", "frame": "not-an-image"})
        response = websocket.receive_json()

    assert response["type"] == "status"
    assert response["signals"]["reason"] == "bad_frame"


def test_websocket_rejects_non_string_frame():
    token = "non-string-frame-test"
    main.CALL_TOKENS[token] = {
        "phone": "9000001240",
        "member_id": token,
        "created": main.time.time(),
    }
    client = TestClient(main.app)

    with client.websocket_connect(f"/call/monitor?token={token}") as websocket:
        assert websocket.receive_json()["type"] == "status"
        websocket.send_json({"type": "frame", "frame": 12345})
        response = websocket.receive_json()

    assert response == {"type": "error", "detail": "invalid_frame"}


def test_websocket_rejects_nonstandard_json_constant():
    token = "nonstandard-json-test"
    main.CALL_TOKENS[token] = {
        "phone": "9000001239",
        "member_id": token,
        "created": main.time.time(),
    }
    client = TestClient(main.app)

    with client.websocket_connect(f"/call/monitor?token={token}") as websocket:
        assert websocket.receive_json()["type"] == "status"
        websocket.send_text("NaN")
        response = websocket.receive_json()

    assert response == {"type": "error", "detail": "invalid_json"}


def test_websocket_enforces_per_participant_frame_rate(monkeypatch):
    token = "frame-rate-limit-test"
    main.CALL_TOKENS[token] = {
        "phone": "9000001237",
        "member_id": token,
        "created": main.time.time(),
    }
    monkeypatch.setattr(main, "MAX_FRAMES_PER_TOKEN_PER_MINUTE", 1)
    client = TestClient(main.app)

    with client.websocket_connect(f"/call/monitor?token={token}") as websocket:
        assert websocket.receive_json()["type"] == "status"
        websocket.send_json({"type": "frame", "frame": VALID_JPEG_DATA_URL})
        assert websocket.receive_json()["type"] == "status"
        websocket.send_json({"type": "frame", "frame": VALID_JPEG_DATA_URL})
        response = websocket.receive_json()
        with pytest.raises(WebSocketDisconnect) as exc_info:
            websocket.receive_json()

    assert response == {"type": "error", "detail": "frame_rate_limit_exceeded"}
    assert exc_info.value.code == 1008


def test_http_frame_rate_is_limited_per_authenticated_user(monkeypatch):
    token = main.issue_token("9000001238")
    monkeypatch.setattr(main, "MAX_FRAMES_PER_TOKEN_PER_MINUTE", 1)
    client = TestClient(main.app)
    headers = {"Authorization": f"Bearer {token}"}

    first = client.post(
        "/call/join-verify",
        headers=headers,
        json={"frames": [VALID_JPEG_DATA_URL]},
    )
    second = client.post(
        "/call/join-verify",
        headers=headers,
        json={"frames": [VALID_JPEG_DATA_URL]},
    )

    assert first.status_code == 200
    assert second.status_code == 429
    assert second.json()["detail"] == "frame_rate_limit_exceeded"


def test_join_verify_rejects_more_than_eight_images():
    token = main.issue_token("9000001236")
    response = TestClient(main.app).post(
        "/call/join-verify",
        headers={"Authorization": f"Bearer {token}"},
        json={"frames": [VALID_JPEG_DATA_URL] * 9},
    )

    assert response.status_code == 422
