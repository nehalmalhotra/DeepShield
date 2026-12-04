"""LiveKit receive-side helpers for the monitoring subscriber.

Two problems these solve on a two-laptop call:

1. "native video stream queue overflow; dropped N frames". The stock
   rtc.VideoStream asks the Rust side to convert EVERY frame (~30 fps) to
   RGB24 and then copies each one into a Python bytearray on the event loop,
   although the monitor analyses one frame every ANALYSIS_INTERVAL_SECONDS
   and keeps only the newest. That copy work holds the GIL and the loop, the
   Rust per-stream queue backs up and drops hundreds of frames in bursts, and
   the frames that do arrive are late. LatestFrameVideoStream keeps the
   native buffer (I420, no per-frame conversion), asks the Rust side for a
   one-frame queue, and only materialises (copies) the newest frame when the
   consumer actually asks for one; every older buffer is released unread.

2. A low simulcast layer. With adaptive stream / dynacast the server may
   forward a small layer to a subscriber that never renders the video.
   request_high_quality() asks for the HIGH layer explicitly. The monitor
   never enables adaptive stream for its own subscriptions (the Python SDK
   leaves RoomOptions.adaptive_stream off; nothing here turns it on) and
   repeats the request whenever the delivered size drops below the best the
   track has delivered (ParticipantPipeline.note_delivered_size).

Uses private parts of livekit==1.1.7 (pinned in requirements.txt); every
call falls back to the stock behaviour if those internals change.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time

from livekit import rtc

logger = logging.getLogger("deepshield.livekit_media")

try:  # private SDK internals, pinned version
    from livekit.rtc._ffi_client import FfiClient, FfiHandle
    from livekit.rtc._proto import ffi_pb2 as _proto_ffi
    from livekit.rtc._proto import track_publication_pb2 as _proto_publication
    from livekit.rtc._proto import video_frame_pb2 as _proto_video
    from livekit.rtc.video_frame import VideoFrame as _VideoFrame
except ImportError:  # pragma: no cover - a different SDK layout
    FfiClient = FfiHandle = None

# Frames the Rust side may queue for this stream before dropping the oldest.
# 1: only the newest frame matters to the monitor.
NATIVE_QUEUE_FRAMES = 1
# The stock class, captured at import so tests that patch rtc.VideoStream
# with a fake keep using their fake.
SDK_VIDEO_STREAM = rtc.VideoStream


class LatestFrameVideoStream(SDK_VIDEO_STREAM):
    """rtc.VideoStream that hands out only the newest frame.

    Frames that arrive while the consumer is busy replace the pending one;
    the replaced native buffer is disposed without being copied. ``dropped``
    counts them (by design, not an error).
    """

    def __init__(self, track, loop=None):
        self._latest_info = None
        self._latest_meta = None
        self._latest_event = asyncio.Event()
        self._eos = False
        self.dropped = 0
        self.delivered = 0
        super().__init__(track, loop=loop, capacity=1, format=None)

    def _create_owned_stream(self):
        req = _proto_ffi.FfiRequest()
        new_video_stream = req.new_video_stream
        new_video_stream.track_handle = self._track._ffi_handle.handle
        new_video_stream.type = _proto_video.VideoStreamType.VIDEO_STREAM_NATIVE
        new_video_stream.normalize_stride = True
        if "queue_size_frames" in new_video_stream.DESCRIPTOR.fields_by_name:
            new_video_stream.queue_size_frames = NATIVE_QUEUE_FRAMES
        resp = FfiClient.instance.request(req)
        return resp.new_video_stream.stream

    async def _run(self):
        while True:
            event = await self._ffi_queue.wait_for(self._is_event)
            video_event = event.video_stream_event
            if video_event.HasField("frame_received"):
                received = video_event.frame_received
                if self._latest_info is not None:
                    # Superseded before anyone read it: release, never copy.
                    FfiHandle(self._latest_info.handle.id).dispose()
                    self.dropped += 1
                self._latest_info = received.buffer
                self._latest_meta = (received.timestamp_us, received.rotation)
                self._latest_event.set()
            elif video_event.HasField("eos"):
                self._eos = True
                self._latest_event.set()
                break
        FfiClient.instance.queue.unsubscribe(self._ffi_queue)

    async def __anext__(self):
        while self._latest_info is None:
            if self._eos or self._task.done():
                raise StopAsyncIteration
            self._latest_event.clear()
            await self._latest_event.wait()
        info, (timestamp_us, rotation) = self._latest_info, self._latest_meta
        self._latest_info = self._latest_meta = None
        self.delivered += 1
        return rtc.VideoFrameEvent(
            frame=_VideoFrame._from_owned_info(info),
            timestamp_us=timestamp_us,
            rotation=rotation,
        )

    async def aclose(self):
        if self._latest_info is not None:
            FfiHandle(self._latest_info.handle.id).dispose()
            self._latest_info = None
        await super().aclose()


def open_video_stream(track):
    """The monitor's stream for one remote camera track: latest-frame-only
    and native format when the SDK supports it, else the stock stream."""
    if rtc.VideoStream is SDK_VIDEO_STREAM and FfiClient is not None:
        try:
            return LatestFrameVideoStream(track)
        except Exception:  # pragma: no cover - SDK internals changed
            logger.exception("Latest-frame video stream unavailable; using the stock one.")
    return rtc.VideoStream(track, capacity=1, format=rtc.VideoBufferType.RGB24)


def request_high_quality(publication, width=1280, height=720):
    """Ask the SFU for the HIGH simulcast layer of a remote video
    publication (and tell it the size the monitor wants, which adaptive
    stream uses to pick a layer). True when the request was sent."""
    if FfiClient is None:
        return False
    handle = getattr(getattr(publication, "_ffi_handle", None), "handle", None)
    if handle is None:
        return False
    sent = False
    try:
        req = _proto_ffi.FfiRequest()
        req.set_remote_track_publication_quality.track_publication_handle = handle
        req.set_remote_track_publication_quality.quality = (
            _proto_publication.VideoQuality.VIDEO_QUALITY_HIGH
        )
        FfiClient.instance.request(req)
        sent = True
        req = _proto_ffi.FfiRequest()
        dimension = req.update_remote_track_publication_dimension
        dimension.track_publication_handle = handle
        dimension.width = int(width)
        dimension.height = int(height)
        FfiClient.instance.request(req)
    except Exception:
        logger.warning("Could not request the HIGH video layer.", exc_info=True)
    return sent


class NativeDropCounter(logging.Filter):
    """Turns the Rust "native video stream queue overflow; dropped N frames"
    warnings into a count. With a one-frame native queue those drops are the
    intended latest-frame-only behaviour; one summary line per
    SUMMARY_SECONDS replaces the bursts of warnings."""

    SUMMARY_SECONDS = 30.0
    MARKER = "native video stream queue overflow; dropped "

    def __init__(self):
        super().__init__()
        self._lock = threading.Lock()
        self.total = 0
        self._window = 0
        self._window_started = time.monotonic()

    def filter(self, record):
        try:
            message = record.getMessage()
        except Exception:
            return True
        index = message.find(self.MARKER)
        if index < 0:
            return True
        digits = "".join(
            ch for ch in message[index + len(self.MARKER):][:12] if ch.isdigit()
        )
        count = int(digits) if digits else 0
        with self._lock:
            self.total += count
            self._window += count
            now = time.monotonic()
            if now - self._window_started < self.SUMMARY_SECONDS:
                return False
            window, self._window = self._window, 0
            self._window_started = now
        logger.info(
            "LIVEKIT_NATIVE_DROPS last_%ds=%d total=%d (stale frames skipped; "
            "the monitor reads only the newest frame)",
            int(self.SUMMARY_SECONDS), window, self.total,
        )
        return False


NATIVE_DROP_COUNTER = NativeDropCounter()


def install_native_drop_counter():
    livekit_logger = logging.getLogger("livekit")
    if NATIVE_DROP_COUNTER not in livekit_logger.filters:
        livekit_logger.addFilter(NATIVE_DROP_COUNTER)
