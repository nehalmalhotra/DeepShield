"""Bound request bodies, image processing, and authenticated message rates."""

import asyncio
from collections import defaultdict, deque
from contextlib import contextmanager
import logging
import math
import os
import threading
import time


def _positive_int(name, default):
    try:
        value = int(os.environ.get(name, str(default)))
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"{name} must be a positive integer") from exc
    if value < 1:
        raise RuntimeError(f"{name} must be a positive integer")
    return value


MAX_ENCODED_FRAME_BYTES = _positive_int("MAX_ENCODED_FRAME_BYTES", 2_000_000)
MAX_FRAME_WIDTH = _positive_int("MAX_FRAME_WIDTH", 1920)
MAX_FRAME_HEIGHT = _positive_int("MAX_FRAME_HEIGHT", 1080)
MAX_FRAME_PIXELS = _positive_int("MAX_FRAME_PIXELS", 2_073_600)
MAX_HTTP_BODY_BYTES = _positive_int("MAX_HTTP_BODY_BYTES", 10_000_000)
MAX_WS_MESSAGE_BYTES = _positive_int("MAX_WS_MESSAGE_BYTES", 4_000_000)
MAX_FRAMES_PER_REQUEST = _positive_int("MAX_FRAMES_PER_REQUEST", 120)
MAX_FRAMES_PER_TOKEN_PER_MINUTE = _positive_int(
    "MAX_FRAMES_PER_TOKEN_PER_MINUTE", 600
)
MAX_MESSAGES_PER_TOKEN_PER_MINUTE = _positive_int(
    "MAX_MESSAGES_PER_TOKEN_PER_MINUTE", 1200
)
MAX_CONCURRENT_FRAME_WORK = _positive_int("MAX_CONCURRENT_FRAME_WORK", 4)
PROVISIONAL_EVIDENCE_TTL_SECONDS = _positive_int(
    "PROVISIONAL_EVIDENCE_TTL_SECONDS", 30 * 24 * 60 * 60
)
if PROVISIONAL_EVIDENCE_TTL_SECONDS > 365 * 24 * 60 * 60:
    raise RuntimeError("PROVISIONAL_EVIDENCE_TTL_SECONDS must not exceed 365 days")
MAX_ENCODED_FRAME_CHARS = 4 * ((MAX_ENCODED_FRAME_BYTES + 2) // 3) + 128
logger = logging.getLogger("deepshield.security")


class RateLimitExceeded(Exception):
    def __init__(self, resource):
        self.resource = resource
        super().__init__(resource)


class SlidingWindowRateLimiter:
    def __init__(self, window_seconds=60):
        self.window_seconds = window_seconds
        self._events = defaultdict(deque)
        self._lock = threading.Lock()

    def consume(self, principal, resource, amount, limit, now=None):
        if amount <= 0:
            return
        now = time.monotonic() if now is None else now
        key = (principal, resource)
        cutoff = now - self.window_seconds
        with self._lock:
            events = self._events[key]
            while events and events[0][0] <= cutoff:
                events.popleft()
            used = sum(count for _, count in events)
            if used + amount > limit:
                raise RateLimitExceeded(resource)
            events.append((now, amount))

            if len(self._events) > 4096:
                stale_keys = []
                for event_key, event_queue in self._events.items():
                    while event_queue and event_queue[0][0] <= cutoff:
                        event_queue.popleft()
                    if not event_queue:
                        stale_keys.append(event_key)
                for stale_key in stale_keys:
                    del self._events[stale_key]


    def retry_after(self, principal, resource, now=None):
        """Whole seconds until the oldest counted event leaves the window
        (at least 1); 0 when nothing is counted."""
        now = time.monotonic() if now is None else now
        with self._lock:
            events = self._events.get((principal, resource))
            if not events:
                return 0
            return max(1, math.ceil(events[0][0] + self.window_seconds - now))

    def reset(self):
        """Forget every counted event (tests)."""
        with self._lock:
            self._events.clear()


rate_limiter = SlidingWindowRateLimiter()
_frame_processing_slots = threading.BoundedSemaphore(MAX_CONCURRENT_FRAME_WORK)
# Enrollment heartbeats (one small frame, MediaPipe only) have their own
# slots, so they never compete with step processing for the slots above.
MAX_CONCURRENT_HEARTBEATS = _positive_int("MAX_CONCURRENT_HEARTBEATS", 2)
_heartbeat_slots = threading.BoundedSemaphore(MAX_CONCURRENT_HEARTBEATS)


class FrameProcessingBusy(Exception):
    pass


@contextmanager
def heartbeat_slot():
    """Yields True with a heartbeat slot held, False when all are busy."""
    acquired = _heartbeat_slots.acquire(blocking=False)
    try:
        yield acquired
    finally:
        if acquired:
            _heartbeat_slots.release()


@contextmanager
def frame_processing_slot():
    if not _frame_processing_slots.acquire(blocking=False):
        raise FrameProcessingBusy
    try:
        yield
    finally:
        _frame_processing_slots.release()


async def run_bounded_frame_work(function, *args):
    if not _frame_processing_slots.acquire(blocking=False):
        raise FrameProcessingBusy
    slot_transferred = False
    task = asyncio.create_task(asyncio.to_thread(function, *args))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        slot_transferred = True

        def release_after_worker_finishes(completed_task):
            if not completed_task.cancelled():
                error = completed_task.exception()
                if error is not None:
                    logger.error(
                        "Frame processing failed after its request was cancelled.",
                        exc_info=(type(error), error, error.__traceback__),
                    )
            _frame_processing_slots.release()

        task.add_done_callback(release_after_worker_finishes)
        raise
    finally:
        if not slot_transferred:
            _frame_processing_slots.release()


class RequestBodyLimitMiddleware:
    """Buffer only bounded HTTP bodies so chunked requests cannot bypass limits."""

    def __init__(self, app, max_body_bytes=MAX_HTTP_BODY_BYTES):
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", ()))
        raw_length = headers.get(b"content-length")
        if raw_length:
            try:
                declared_length = int(raw_length)
            except ValueError:
                await self._reject(send, 400, b"invalid_content_length")
                return
            if declared_length < 0 or declared_length > self.max_body_bytes:
                await self._reject(send, 413, b"request_body_too_large")
                return

        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            if message["type"] != "http.request":
                continue
            body.extend(message.get("body", b""))
            if len(body) > self.max_body_bytes:
                await self._reject(send, 413, b"request_body_too_large")
                return
            if not message.get("more_body", False):
                break

        buffered_body = bytes(body)
        body_sent = False

        async def replay_body():
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {
                    "type": "http.request",
                    "body": buffered_body,
                    "more_body": False,
                }
            return await receive()

        await self.app(scope, replay_body, send)

    @staticmethod
    async def _reject(send, status, message):
        body = message + b"\n"
        await send({
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"text/plain; charset=utf-8"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        })
        await send({"type": "http.response.body", "body": body})
