import base64 as _base64
import asyncio
import hashlib
import inspect
import json
import logging
import math
import os
import random
import secrets
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, List, Optional
from uuid import uuid4

import cv2
import numpy as np
from dotenv import load_dotenv
from fastapi.concurrency import run_in_threadpool
from fastapi import Depends, FastAPI, Header, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from livekit import api as livekit_api
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

# backend/.env, wherever the process was started from. Loaded before config
# so its values are what load_settings() validates.
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

# Validates APP_ENV, JWT_SECRET and LiveKit settings at import: a production
# start with a missing/placeholder secret fails here (see config.py).
from config import APP_ENV, settings  # noqa: E402

import calibration_log
import cv_engine
import escalation
import ml_signals
import sessions
import rooms
from api.auth import generate_otp, get_otp_name, is_otp_on_cooldown, verify_otp
from auth_jwt import TokenError, decode_token, issue_token
from database.mongo import users_collection
from escalation import EscalationTracker
from validators.landmarkUtils import (
    getEAR, getEyebrowRaise, getMouthOpening, getPitch, getSmileRatio, getYaw,
)
from validators.promptMapping import SIMULTANEOUS_PROMPTS, TIME_BASED_PROMPTS
from validators.thresholds import THRESHOLDS
from validators.occlusionChallenge import OCCLUSION_PROMPTS, OcclusionChallengeEvaluator
from validators.behavioralProfile import build_behavioral_profile
from validators.behavioralBaselineLoader import load_established_behavioral_baseline_from_collection
from validators.behavioralRisk import assess_live_behaviour
from security_limits import (
    MAX_ENCODED_FRAME_BYTES,
    MAX_ENCODED_FRAME_CHARS,
    MAX_FRAME_HEIGHT,
    MAX_FRAME_PIXELS,
    MAX_FRAME_WIDTH,
    MAX_FRAMES_PER_REQUEST,
    MAX_FRAMES_PER_TOKEN_PER_MINUTE,
    MAX_MESSAGES_PER_TOKEN_PER_MINUTE,
    MAX_WS_MESSAGE_BYTES,
    FrameProcessingBusy,
    RateLimitExceeded,
    RequestBodyLimitMiddleware,
    frame_processing_slot,
    rate_limiter,
    run_bounded_frame_work,
)


def _development_explicit():
    """True only when development was selected explicitly: the validated
    setting AND the live environment both say so (APP_ENV defaults to
    production when unset)."""
    return (
        APP_ENV == "development"
        and os.getenv("APP_ENV", "production").strip().lower() == "development"
    )


logger = logging.getLogger("deepshield")

app = FastAPI()
# Bounded request bodies (MAX_HTTP_BODY_BYTES), chunked uploads included.
app.add_middleware(RequestBodyLimitMiddleware)

# ── CORS ──────────────────────────────────────────────────────────────────────
allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Call tokens (in-memory, for /call/join-verify + /call/monitor) ─────────────
CALL_TOKENS = {}
CALL_TOKEN_TTL_SECONDS = 3600
CHALLENGE_TIMEOUT_SECONDS = float(os.getenv("CHALLENGE_TIMEOUT_SECONDS", "20"))
# A challenge_response carries ~10 fps x duration_seconds frames; anything
# past this many is ignored rather than run through the CV engine.
CHALLENGE_MAX_FRAMES = 150
# Longest the monitor socket waits for a message before re-checking an
# outstanding challenge's deadline and the frame watchdog (a challenge can be
# raised by the scorer while the reader is already waiting).
MONITOR_POLL_SECONDS = 1.0


def _evict_expired_call_tokens():
    now = time.time()
    expired_tokens = [
        token for token, record in CALL_TOKENS.items()
        if now - record["created"] > CALL_TOKEN_TTL_SECONDS
    ]
    for token in expired_tokens:
        del CALL_TOKENS[token]

DEFAULT_PROMPT_COUNT = 3
DEFAULT_MAX_DURATION_MS = 6000

# Seconds a client should record for a challenge prompt that the CV engine has
# no explicit duration for. THRESHOLDS (validators/thresholds.py) carries a
# "duration" in ms for the five time-based prompts only; every other prompt is
# a short discrete action, and 5s is the capture window the enrollment client
# already uses for those.
DEFAULT_CHALLENGE_DURATION_SECONDS = 5.0

# ── Occlusion challenges (validators/occlusionChallenge.py, from
# deepshield-updates). Issued on entering yellow when available; never on a
# timer. The client records OCCLUSION_CAPTURE_SECONDS of ~10 fps frames after
# pressing Start, exactly like a regular challenge.
OCCLUSION_CHALLENGES_ENABLED = os.getenv("OCCLUSION_CHALLENGES", "1") != "0"
OCCLUSION_CAPTURE_SECONDS = float(os.getenv("OCCLUSION_CAPTURE_SECONDS", "8"))
OCCLUSION_REQUIRED_CONSECUTIVE_FRAMES = int(os.getenv("OCCLUSION_REQUIRED_CONSECUTIVE_FRAMES", "3"))
OCCLUSION_RELEASE_CONSECUTIVE_FRAMES = int(os.getenv("OCCLUSION_RELEASE_CONSECUTIVE_FRAMES", "2"))
if (
    not math.isfinite(OCCLUSION_CAPTURE_SECONDS)
    or OCCLUSION_CAPTURE_SECONDS <= 0
    or OCCLUSION_REQUIRED_CONSECUTIVE_FRAMES < 1
    or OCCLUSION_RELEASE_CONSECUTIVE_FRAMES < 1
):
    raise RuntimeError("Occlusion challenge settings must be positive")
if escalation.OCCLUSION_FAILURE_ACTION not in (
    escalation.OCCLUSION_FAILURE_YELLOW_FLAG, escalation.OCCLUSION_FAILURE_RED,
):
    raise RuntimeError("escalation.OCCLUSION_FAILURE_ACTION must be 'yellow_flag' or 'red'")


def challenge_duration_seconds(prompt_key):
    """Capture duration, in seconds, for one challenge prompt.

    Single source of truth for clients: the CV engine's own THRESHOLDS
    duration where there is one, else DEFAULT_CHALLENGE_DURATION_SECONDS.
    """
    if prompt_key in OCCLUSION_PROMPTS:
        return OCCLUSION_CAPTURE_SECONDS
    duration_ms = THRESHOLDS.get(prompt_key, {}).get("duration")
    if duration_ms:
        return round(duration_ms / 1000.0, 3)
    return DEFAULT_CHALLENGE_DURATION_SECONDS


def challenge_kind(prompt_key):
    """escalation.CHALLENGE_OCCLUSION for an occlusion prompt, else regular."""
    if prompt_key in OCCLUSION_PROMPTS:
        return escalation.CHALLENGE_OCCLUSION
    return escalation.CHALLENGE_REGULAR


def challenge_instruction(prompt_key):
    """Human-readable instruction for a challenge prompt."""
    if prompt_key in OCCLUSION_PROMPTS:
        return OCCLUSION_PROMPTS[prompt_key]
    return prompt_key.replace("_together", "").replace("_", " ").strip().capitalize()


def challenge_message(prompt_key, started_at=None, reason="yellow"):
    """The full `challenge` payload, deadline included.

    timeout_seconds is the server's own CHALLENGE_TIMEOUT_SECONDS: the socket
    stops waiting for a challenge_response that long after the challenge was
    FIRST issued, and an unanswered challenge resolves as failed.

    remaining_seconds is what a client should actually count down from. On a
    first issue it equals timeout_seconds; on a reconnect re-issue, `started_at`
    is the original challenge_started_at and the remainder is what is really
    left, so a resumed challenge does not show a countdown the server will not
    honour.
    """
    if started_at is None:
        remaining = CHALLENGE_TIMEOUT_SECONDS
    else:
        remaining = max(0.0, CHALLENGE_TIMEOUT_SECONDS - (time.time() - started_at))

    return {
        "type": "challenge",
        "prompt": prompt_key,
        "kind": challenge_kind(prompt_key),
        "instruction": challenge_instruction(prompt_key),
        "reason": reason,
        "timeout_seconds": CHALLENGE_TIMEOUT_SECONDS,
        "duration_seconds": challenge_duration_seconds(prompt_key),
        "remaining_seconds": round(remaining, 3),
    }


# ── Auth dependency ──────────────────────────────────────────────────────────
def require_auth(authorization: str = Header(None)):
    """Validate the Bearer JWT, return its payload (contains 'phone')."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="missing_token")

    token = authorization.split(" ", 1)[1].strip()

    try:
        return decode_token(token)
    except TokenError as exc:
        raise HTTPException(status_code=401, detail=exc.reason)


# ── Request Models ────────────────────────────────────────────────────────────
class SendOtpRequest(BaseModel):
    phone: str
    name: str

    @field_validator("phone")
    @classmethod
    def validate_phone(cls, value):
        if not ((len(value) == 10 and value.isdigit()) or
                (len(value) == 13 and value.startswith("+91") and value[3:].isdigit())):
            raise ValueError("phone must be 10 digits, optionally prefixed with +91")
        return value


class VerifyOtpRequest(BaseModel):
    phone: str
    otp: str

    @field_validator("phone")
    @classmethod
    def validate_phone(cls, value):
        if not ((len(value) == 10 and value.isdigit()) or
                (len(value) == 13 and value.startswith("+91") and value[3:].isdigit())):
            raise ValueError("phone must be 10 digits, optionally prefixed with +91")
        return value


# One base64 image in a request body. Longer strings are rejected by request
# validation (422) before anything is decoded.
FramePayload = Annotated[str, StringConstraints(max_length=MAX_ENCODED_FRAME_CHARS)]

# Most frames /call/join-verify accepts in one request. Only the first
# escalation.JOIN_MAX_FRAMES are examined; this bounds the request itself.
JOIN_VERIFY_MAX_FRAMES = 8


class VerifyPromptRequest(BaseModel):
    session_id: str
    prompt_index: int
    frames: List[FramePayload] = Field(default_factory=list, max_length=MAX_FRAMES_PER_REQUEST)
    timestamps: List[float] = Field(default_factory=list, max_length=MAX_FRAMES_PER_REQUEST)
    monitor_frames: List[FramePayload] = Field(default_factory=list, max_length=MAX_FRAMES_PER_REQUEST)
    monitor_timestamps: List[float] = Field(default_factory=list, max_length=MAX_FRAMES_PER_REQUEST)
    reveal_shown_at: Optional[float] = None


class EnrollmentConsentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str
    consent: bool


class JoinVerifyRequest(BaseModel):
    frames: List[FramePayload] = Field(default_factory=list, max_length=JOIN_VERIFY_MAX_FRAMES)
    # Session id of a gaze test (see /enroll/gaze-*, dot_count=2 for a call
    # join) that has already been fully revealed + verified. join-verify
    # can't itself run a live multi-round dot reveal inside one POST, so it
    # gates on a gaze session completed just beforehand via those endpoints.
    gaze_session_id: Optional[str] = None


class JoinOcclusionRequest(BaseModel):
    # The join_id from /call/join-verify's occlusion step.
    join_id: str
    # ~10 fps x duration_seconds of the user performing the prompt.
    frames: List[FramePayload] = Field(default_factory=list, max_length=MAX_FRAMES_PER_REQUEST)


class GazeVerifyRequest(BaseModel):
    session_id: str
    index: int
    frames: List[FramePayload] = Field(default_factory=list, max_length=MAX_FRAMES_PER_REQUEST)
    timestamps: List[float] = Field(default_factory=list, max_length=MAX_FRAMES_PER_REQUEST)


# ── Bounded JPEG/PNG decoding for every image-processing route ───────────────
# (ported from deepshield-updates). The image header is checked against the
# configured size limits BEFORE OpenCV decodes anything, so an oversized or
# malformed payload costs a header parse, not a full decode. Anything that is
# not a well-formed JPEG/PNG within the limits decodes to None -- which
# score_frame() reports as bad_frame, exactly as before.
def _encoded_image_dimensions(image_bytes):
    if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        if len(image_bytes) < 24 or image_bytes[12:16] != b"IHDR":
            return None
        width = int.from_bytes(image_bytes[16:20], "big")
        height = int.from_bytes(image_bytes[20:24], "big")
        return width, height

    if not image_bytes.startswith(b"\xff\xd8"):
        return None

    start_of_frame_markers = {
        0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
        0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF,
    }
    offset = 2
    while offset < len(image_bytes):
        if image_bytes[offset] != 0xFF:
            return None
        while offset < len(image_bytes) and image_bytes[offset] == 0xFF:
            offset += 1
        if offset >= len(image_bytes):
            return None
        marker = image_bytes[offset]
        offset += 1
        if marker in {0xD8, 0xD9, 0x01, *range(0xD0, 0xD8)}:
            continue
        if marker == 0xDA:
            return None
        if offset + 2 > len(image_bytes):
            return None
        segment_length = int.from_bytes(image_bytes[offset:offset + 2], "big")
        if segment_length < 2 or offset + segment_length > len(image_bytes):
            return None
        if marker in start_of_frame_markers:
            if segment_length < 7:
                return None
            height = int.from_bytes(image_bytes[offset + 3:offset + 5], "big")
            width = int.from_bytes(image_bytes[offset + 5:offset + 7], "big")
            return width, height
        offset += segment_length
    return None


def _decode_frame(dataurl):
    if not isinstance(dataurl, str) or not dataurl:
        return None
    if len(dataurl) > MAX_ENCODED_FRAME_CHARS:
        logger.warning("Rejected oversized encoded frame payload.")
        return None

    try:
        if dataurl.startswith("data:"):
            header, separator, payload = dataurl.partition(",")
            if (
                not separator
                or ";base64" not in header.lower()
                or header.lower().split(";", 1)[0]
                not in {"data:image/jpeg", "data:image/png"}
            ):
                return None
        else:
            payload = dataurl
        img_bytes = _base64.b64decode(payload, validate=True)
        if not img_bytes or len(img_bytes) > MAX_ENCODED_FRAME_BYTES:
            return None
        dimensions = _encoded_image_dimensions(img_bytes)
        if dimensions is None:
            return None
        width, height = dimensions
        if (
            width < 1
            or height < 1
            or width > MAX_FRAME_WIDTH
            or height > MAX_FRAME_HEIGHT
            or width * height > MAX_FRAME_PIXELS
        ):
            logger.warning("Rejected image frame dimensions outside configured limits.")
            return None
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None or frame.ndim != 3:
            return None
        decoded_height, decoded_width = frame.shape[:2]
        if (
            decoded_width != width
            or decoded_height != height
            or decoded_width * decoded_height > MAX_FRAME_PIXELS
        ):
            return None
        return frame
    except (ValueError, TypeError, cv2.error):
        logger.warning("Rejected malformed image frame payload.")
        return None


# ── Per-user frame budgets and the bounded CV worker pool ────────────────────
def _consume_http_frame_budget(principal, frame_count):
    if frame_count > MAX_FRAMES_PER_REQUEST:
        raise HTTPException(status_code=413, detail="too_many_frames")
    try:
        rate_limiter.consume(principal, "frames", frame_count,
                             MAX_FRAMES_PER_TOKEN_PER_MINUTE)
    except RateLimitExceeded as exc:
        raise HTTPException(
            status_code=429, detail="frame_rate_limit_exceeded",
            headers={"Retry-After": "60"},
        ) from exc


@contextmanager
def _http_frame_processing_slot():
    try:
        with frame_processing_slot():
            yield
    except FrameProcessingBusy as exc:
        raise HTTPException(
            status_code=503, detail="frame_processing_busy",
            headers={"Retry-After": "1"},
        ) from exc


# WS message types that carry image payloads, and where.
_WS_SINGLE_FRAME_TYPES = {"frame", "occlusion_frame"}


async def _receive_ws_json(websocket, principal):
    """Receive one JSON object from a call WebSocket, enforcing the message
    size cap and the per-participant message and frame budgets.

    Returns the parsed dict, or None when the message was rejected with an
    `error` reply (the socket stays open). Over-budget or oversized messages
    close the socket (1008 / 1009) and raise WebSocketDisconnect.

    An empty `frame` string is allowed through: it scores as bad_frame (no
    face), exactly as an undecodable frame does.
    """
    message = await websocket.receive()
    if message["type"] == "websocket.disconnect":
        raise WebSocketDisconnect(message.get("code", 1000))

    text = message.get("text")
    if text is None:
        await websocket.send_json({"type": "error", "detail": "text_json_required"})
        return None
    if len(text) > MAX_WS_MESSAGE_BYTES or len(text.encode("utf-8")) > MAX_WS_MESSAGE_BYTES:
        await websocket.close(code=1009, reason="message_too_large")
        raise WebSocketDisconnect(1009)

    try:
        rate_limiter.consume(principal, "messages", 1, MAX_MESSAGES_PER_TOKEN_PER_MINUTE)
    except RateLimitExceeded:
        await websocket.send_json({"type": "error", "detail": "rate_limit_exceeded"})
        await websocket.close(code=1008, reason="rate_limit_exceeded")
        raise WebSocketDisconnect(1008)

    def reject_nonstandard_json_constant(value):
        raise ValueError(f"non-standard JSON constant: {value}")

    try:
        payload = json.loads(text, parse_constant=reject_nonstandard_json_constant)
    except (ValueError, RecursionError):
        await websocket.send_json({"type": "error", "detail": "invalid_json"})
        return None
    if not isinstance(payload, dict):
        await websocket.send_json({"type": "error", "detail": "json_object_required"})
        return None

    message_type = payload.get("type")
    frame_payloads = []
    if message_type in _WS_SINGLE_FRAME_TYPES:
        frame_payloads = [payload.get("frame", "")]
    elif message_type == "challenge_response":
        frame_payloads = payload.get("frames") or []
        if not isinstance(frame_payloads, list):
            await websocket.send_json({"type": "error", "detail": "invalid_frames"})
            return None

    if len(frame_payloads) > MAX_FRAMES_PER_REQUEST:
        await websocket.send_json({"type": "error", "detail": "too_many_frames"})
        return None
    if any(not isinstance(frame, str) or len(frame) > MAX_ENCODED_FRAME_CHARS
           for frame in frame_payloads):
        await websocket.send_json({"type": "error", "detail": "invalid_frame"})
        return None

    try:
        rate_limiter.consume(principal, "frames", len(frame_payloads),
                             MAX_FRAMES_PER_TOKEN_PER_MINUTE)
    except RateLimitExceeded:
        await websocket.send_json({"type": "error", "detail": "frame_rate_limit_exceeded"})
        await websocket.close(code=1008, reason="frame_rate_limit_exceeded")
        raise WebSocketDisconnect(1008)

    return payload


def _prompt_meta(prompt_key, index):
    """Build the client-facing {id, type, instruction, max_duration_ms} for
    a prompt. Directional prompts are shown unresolved (late reveal)."""
    if prompt_key in TIME_BASED_PROMPTS:
        ptype = "time_based"
        max_duration_ms = THRESHOLDS.get(prompt_key, {}).get("duration", DEFAULT_MAX_DURATION_MS) + 2000
    elif prompt_key in SIMULTANEOUS_PROMPTS:
        ptype = "simultaneous"
        max_duration_ms = DEFAULT_MAX_DURATION_MS
    else:
        ptype = "sequential"
        max_duration_ms = DEFAULT_MAX_DURATION_MS

    display_key = sessions.make_unresolved(prompt_key) if sessions.is_directional(prompt_key) else prompt_key
    instruction = display_key.replace("_together", "").replace("_", " ").strip().capitalize()

    return {
        "id": index,
        "type": ptype,
        "instruction": instruction,
        "max_duration_ms": max_duration_ms,
    }


# ── Calibration logging (Section 2) ─────────────────────────────────────────
# Purely diagnostic: never affects validation behavior (cv_engine.validate_prompt
# is called separately and its result is what actually decides ok/liveness_ok).
# OFF unless DEBUG_METRICS=1 is set explicitly, and never outside an explicit
# APP_ENV=development. The same gate also lets a monitor client override its
# score (debug_score) and assert its own challenge result (passed), so it must
# never be on by default.
def _debug_metrics_enabled():
    return _development_explicit() and os.getenv("DEBUG_METRICS") == "1"


def _log_debug_metrics(prompt, landmarks_sequence, ts_sequence):
    """Log a compact per-frame metrics table plus a min/max/mean summary
    and the threshold entry for `prompt`, so raw signal values can be
    compared against THRESHOLDS while calibrating."""
    if not landmarks_sequence:
        return

    ears, smiles, yaws, pitches, eb_raises, m_opens, gaze_xs, gaze_ys = ([] for _ in range(8))

    print(f"{'idx':>4} {'ts':>10} {'EAR':>8} {'smile':>8} {'yaw':>8} {'pitch':>8} "
          f"{'ebRaise':>8} {'mOpen':>8} {'gazeX':>8} {'gazeY':>8}")

    for i, lm in enumerate(landmarks_sequence):
        ear, smile, yaw, pitch = getEAR(lm), getSmileRatio(lm), getYaw(lm), getPitch(lm)
        eb, mo = getEyebrowRaise(lm), getMouthOpening(lm)
        gx, gy = cv_engine.estimate_gaze(lm)

        ears.append(ear); smiles.append(smile); yaws.append(yaw); pitches.append(pitch)
        eb_raises.append(eb); m_opens.append(mo); gaze_xs.append(gx); gaze_ys.append(gy)

        ts_val = ts_sequence[i] if i < len(ts_sequence) else i * 150
        print(f"{i:>4} {ts_val:>10.0f} {ear:>8.4f} {smile:>8.4f} {yaw:>8.4f} {pitch:>8.4f} "
              f"{eb:>8.4f} {mo:>8.4f} {gx:>8.4f} {gy:>8.4f}")

    def _stats(arr):
        return f"min={min(arr):.4f} max={max(arr):.4f} mean={sum(arr) / len(arr):.4f}"

    print(f"SUMMARY [{prompt}] EAR({_stats(ears)}) smile({_stats(smiles)}) "
          f"yaw({_stats(yaws)}) pitch({_stats(pitches)}) ebRaise({_stats(eb_raises)}) "
          f"mOpen({_stats(m_opens)}) gazeX({_stats(gaze_xs)}) gazeY({_stats(gaze_ys)})")
    print(f"THRESHOLDS[{prompt}] = {THRESHOLDS.get(prompt, 'N/A')}")


# Read the real default straight off check_gaze_at_target's signature rather
# than hardcoding it here, so this diagnostic can never drift from the
# actual tolerance cv_engine uses to decide pass/fail.
_GAZE_TOLERANCE_DEFAULT = inspect.signature(cv_engine.check_gaze_at_target).parameters["tolerance"].default


def _log_gaze_debug_metrics(index, num_frames, decoded_count, landmarks_sequence, target_x, target_y, detail):
    """Diagnostic-only (gated on DEBUG_METRICS): never affects the pass/fail
    decision — `detail` is the exact dict cv_engine.gaze_check_detail()
    already produced for this call, so nothing here is recomputed and
    nothing can drift out of sync with the actual decision. Logs, per
    submitted frame, whether it decoded and the landmark count found
    (that part happens in the caller's loop), then one summary line with
    the computed baseline, dx/dy (peak baseline-relative displacement —
    the real calibration signal, since GAZE_MOVEMENT_MIN_X/_Y, not
    `tolerance`, is what dx/dy get compared against on required axes) and
    both per-axis mins, so a rejected gaze attempt can be diagnosed
    instantly as decode failure / no-face / no-iris / genuinely off-gaze.
    """
    faces = len(landmarks_sequence)
    iris_frames = sum(1 for lm in landmarks_sequence if lm is not None and len(lm) >= 478)
    passed = detail["passed"]
    mins = f"GAZE_MOVEMENT_MIN_X={cv_engine.GAZE_MOVEMENT_MIN_X} GAZE_MOVEMENT_MIN_Y={cv_engine.GAZE_MOVEMENT_MIN_Y}"

    if detail["baseline"] is not None:
        baseline_x, baseline_y = detail["baseline"]
        dx, dy = detail["dx"], detail["dy"]
        dx_str = f"{dx:.4f}" if dx is not None else "N/A"
        dy_str = f"{dy:.4f}" if dy is not None else "N/A"
        print(f"GAZE[{index}] baseline=({baseline_x:.4f},{baseline_y:.4f}) "
              f"target=({target_x:.4f},{target_y:.4f}) dx={dx_str} dy={dy_str} "
              f"{mins} tolerance={_GAZE_TOLERANCE_DEFAULT} "
              f"x_required={detail['x_required']} y_required={detail['y_required']} reason={detail['reason']}")
    else:
        print(f"GAZE[{index}] baseline=N/A (no landmarked frames) "
              f"target=({target_x:.4f},{target_y:.4f}) {mins} "
              f"tolerance={_GAZE_TOLERANCE_DEFAULT} reason={detail['reason']}")

    print(f"GAZE index={index} frames={num_frames} decoded={decoded_count} faces={faces} "
          f"iris={iris_frames} target=({target_x:.4f},{target_y:.4f}) result={'PASS' if passed else 'FAIL'}")


# ════════════════════════════════════════════════════════════════════════════
# Internal orchestration for the /auth, /enroll, and /call routes.
# ════════════════════════════════════════════════════════════════════════════

def _do_send_otp(phone, name):
    if not phone or not name:
        raise HTTPException(status_code=400, detail="phone and name are required")
    if is_otp_on_cooldown(phone):
        raise HTTPException(status_code=429, detail="otp_cooldown")

    otp = generate_otp(phone, name)

    response = {"ok": True}
    if _development_explicit():
        print(f"[DEV ONLY] OTP: {otp}", flush=True)
        response["dev_otp"] = otp

    return response


def _new_member_id():
    """A stable, non-guessable public id for one account.

    12 hex chars. Generated once per user record and never changed: it is the
    identity the room protocol and the extension key members by, because
    phone_masked (****** + last 4) is a display field two accounts can share.
    """
    return secrets.token_hex(6)


def ensure_member_id(user, phone):
    """The record's member_id, generated and persisted if it has none.

    Lazy backfill for records created before member ids existed, so an old
    account gets one the first time it needs it rather than on a migration.
    """
    member_id = (user or {}).get("member_id")
    if member_id:
        return member_id

    member_id = _new_member_id()
    users_collection.update_one({"phone": phone}, {"$set": {"member_id": member_id}})
    if user is not None:
        user["member_id"] = member_id
    return member_id


def _upsert_user(phone, name):
    """Create or update the single users_collection record for `phone`.

    There is exactly one record per phone for the whole lifetime of the
    account: it is born here at verify-otp time (holding phone, name and
    member_id) and later gains face_encoding/baseline/liveness_sessions when
    the user enrolls.

    The display name is write-once. It is set from the first OTP that creates
    the record and never overwritten, so a later send-otp submitting a
    different name cannot rename an enrolled identity that other people in a
    call see. Returns the name now stored on the record, which is what the
    JWT and every call session carry -- never the newly submitted one.
    """
    user = users_collection.find_one({"phone": phone})

    if user is None:
        users_collection.insert_one({
            "phone": phone, "name": name, "member_id": _new_member_id(),
        })
        return name

    ensure_member_id(user, phone)

    stored_name = user.get("name")
    if stored_name:
        return stored_name

    if name:
        users_collection.update_one({"phone": phone}, {"$set": {"name": name}})
        return name

    return stored_name


def _do_verify_otp(phone, otp):
    if not phone or not otp:
        raise HTTPException(status_code=400, detail="phone and otp are required")

    # Read the name off the OTP record first — verify_otp() consumes it.
    name = get_otp_name(phone)

    if not verify_otp(phone, otp):
        raise HTTPException(status_code=401, detail="invalid_otp")

    name = _upsert_user(phone, name)
    token = issue_token(phone, name)
    return {"ok": True, "token": token}


def _do_challenge(phone):
    session_id, session = sessions.create_session(phone=phone, prompt_count=DEFAULT_PROMPT_COUNT)
    prompts_meta = [_prompt_meta(p, i) for i, p in enumerate(session["prompts"])]
    return {"session_id": session_id, "prompts": prompts_meta}


# ── Enrollment consent (ported from deepshield-updates) ───────────────────────
# The user must consent, per enrollment session, before any action-prompt
# frame is processed; the consent record is stored with the baseline.
ENROLLMENT_CONSENT_VERSION = "deepshield-enrollment-v1"


def _consent_valid(consent):
    return (
        isinstance(consent, dict)
        and consent.get("version") == ENROLLMENT_CONSENT_VERSION
        and isinstance(consent.get("consented_at"), datetime)
    )


def _do_enrollment_consent(session_id, phone, consent):
    session = sessions.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="invalid_session")
    sessions.assert_owner(session, phone)
    if consent is not True:
        raise HTTPException(status_code=400, detail="enrollment_consent_required")
    if session.get("baseline_committed"):
        raise HTTPException(status_code=409, detail="enrollment_already_completed")

    existing = session.get("enrollment_consent")
    if existing is None:
        existing = {
            "version": ENROLLMENT_CONSENT_VERSION,
            "consented_at": datetime.now(timezone.utc),
        }
        session["enrollment_consent"] = existing
    return {"ok": True, "consented_at": existing["consented_at"]}


# ── Behavioural measurements (advisory only; from deepshield-updates) ─────────
# Blink / mouth / head-movement features are measured on enrollment frames,
# summarised into a per-user profile once a whole enrollment passes, and
# compared during calls. The result is DISPLAY ONLY: nothing here feeds the
# escalation tracker, a badge, a challenge or a join decision, and any error
# in it is logged and swallowed.
BEHAVIORAL_RISK_ASSESSMENT_INTERVAL_SECONDS = float(
    os.getenv("BEHAVIORAL_RISK_ASSESSMENT_INTERVAL_SECONDS", "5")
)


def _record_behavioral_attempt(session, session_id, prompt_index, decoded):
    """Record one verify-prompt call's frames as a behavioural attempt.
    `decoded` is [(index, frame, landmarks_or_None, timestamp_ms)]. Returns
    the attempt number, or None if nothing could be recorded."""
    try:
        with session["behavioral_lock"]:
            number = sessions.next_behavioral_attempt_number(session, prompt_index)
            attempt = sessions.begin_behavioral_attempt(session, session_id, prompt_index, number)
            try:
                for idx, frame, landmarks, ts in decoded:
                    sessions.record_behavioral_frame(
                        session, attempt,
                        f"{session_id}:{prompt_index}:{number}:{idx}", idx,
                        hashlib.sha256(frame.tobytes()).hexdigest(),
                        landmarks, ts,
                    )
            finally:
                sessions.close_behavioral_attempt(session, attempt)
        return number
    except Exception as exc:  # advisory: never let it affect enrollment
        logger.warning("Behavioural attempt not recorded (%s).", type(exc).__name__)
        return None


def _behavioral_profile_for(session, previous_profile):
    """build_behavioral_profile() for a fully passed session, or None."""
    try:
        return build_behavioral_profile(
            session, session["session_id"],
            previous_profile=previous_profile,
            created_at=datetime.now(timezone.utc),
        )
    except Exception as exc:
        logger.warning("Behavioural profile not built (%s: %s).", type(exc).__name__, exc)
        return None


def _append_behavioral_session(session, phone):
    """A fully passed re-verification of an already-enrolled user adds this
    session's behavioural measurements to their profile (a profile needs
    several sessions to become "established"). The face baseline is never
    touched. Returns True if the profile was updated."""
    results = session.get("prompt_results_by_index") or []
    if not phone or not results or not all(r and r.get("ok") for r in results):
        return False
    user = users_collection.find_one({"phone": phone})
    if not user or not user.get("face_encoding"):
        return False
    profile = _behavioral_profile_for(session, user.get("behavioral_profile"))
    if profile is None:
        return False
    users_collection.update_one({"phone": phone}, {"$set": {"behavioral_profile": profile}})
    return True


def _load_behavioral_baseline(phone):
    try:
        return load_established_behavioral_baseline_from_collection(users_collection, phone)
    except Exception as exc:
        logger.warning("Behavioural baseline not loaded (%s).", type(exc).__name__)
        return None


def _do_reveal(session_id, index, phone):
    session = sessions.SESSIONS.get(session_id)
    if session is not None:
        sessions.assert_owner(session, phone)
    return sessions.reveal(session_id, index)


def _do_verify_prompt(phone, session_id, prompt_index, frames, timestamps,
                       monitor_frames, monitor_timestamps, reveal_shown_at):
    """Runs `def` (threadpool) — this does frame decode + real CV work
    (cv_engine, Section 2) + the real dlib face encoder (ml_signals),
    never `async def`."""
    session = sessions.get_session(session_id) if session_id else None

    if session_id is not None and session is None:
        return {"ok": False, "detail": "invalid_session"}

    if session is not None:
        sessions.assert_owner(session, phone)
        if prompt_index is None or not (0 <= prompt_index < len(session["prompts"])):
            return {"ok": False, "detail": "invalid_session"}
        prompt = session["prompts"][prompt_index]
    else:
        return {"ok": False, "detail": "invalid_session"}

    # No frame is processed for an enrollment the user has not consented to.
    if not _consent_valid(session.get("enrollment_consent")):
        return {"ok": False, "detail": "enrollment_consent_required"}

    if not frames:
        return {"ok": False, "detail": "No frames received"}

    # ── Extract landmarks per frame via cv_engine (real MediaPipe now) ──────
    landmarks_sequence = []
    candidate_frames = []
    ts_sequence = []
    decoded = []

    for idx, dataurl in enumerate(frames):
        frame = _decode_frame(dataurl)
        if frame is None:
            continue

        landmarks = cv_engine.extract_landmarks(frame)
        ts = timestamps[idx] if idx < len(timestamps) else idx * 150
        decoded.append((idx, frame, landmarks, ts))

        if landmarks is not None:
            landmarks_sequence.append(landmarks)
            candidate_frames.append(frame)
            ts_sequence.append(ts)

    # Behavioural measurements for this attempt (advisory; never decides ok).
    attempt_number = _record_behavioral_attempt(session, session_id, prompt_index, decoded)

    if len(landmarks_sequence) == 0:
        return {"ok": False, "detail": "No face landmarks detected"}

    if _debug_metrics_enabled():
        _log_debug_metrics(prompt, landmarks_sequence, ts_sequence)

    # ── Monitor-frame continuity + identity checks ─────────────────────────
    if monitor_frames:
        monitor_present_flags = []
        monitor_ts = []
        landmarked_monitor_frames = []

        for i, dataurl in enumerate(monitor_frames):
            ts = monitor_timestamps[i] if i < len(monitor_timestamps) else None
            monitor_ts.append(ts)

            frame = _decode_frame(dataurl)
            if frame is None:
                monitor_present_flags.append(False)
                continue

            landmarks = cv_engine.extract_landmarks(frame)
            monitor_present_flags.append(landmarks is not None)

            if landmarks is not None:
                landmarked_monitor_frames.append(frame)

        sessions.check_monitor_continuity(session, monitor_ts, monitor_present_flags)

        if landmarked_monitor_frames:
            # One representative encoding per verify-prompt call. Only the
            # middle frame is encoded: real dlib costs ~100 ms a frame, and
            # the old code picked the middle one anyway after encoding all.
            mid = landmarked_monitor_frames[len(landmarked_monitor_frames) // 2]
            enc = ml_signals.compute_encoding(mid)
            if enc is not None:  # no face / two faces: skip, don't poison the check
                session["monitor_encodings"].append(enc)
                sessions.check_identity_consistency(session)

    # ── Liveness validation via cv_engine (real, Section 2) ─────────────────
    liveness_ok = cv_engine.validate_prompt(prompt, landmarks_sequence, ts_sequence)

    reaction_ms = _compute_reaction_ms(prompt, landmarks_sequence, ts_sequence, reveal_shown_at)

    if not liveness_ok:
        sessions.record_prompt_result(session, prompt, False, reaction_ms,
                                      prompt_index, attempt_number)
        return _finalize_response(False, f"Liveness failed for prompt: {prompt}", session, prompt_index, phone)

    # ── Face-match via the real dlib encoder ──────────────────────────────────
    # A frame with no face or two faces yields None and proves nothing; it is
    # dropped. If NO sampled frame yields a single-face encoding the prompt
    # fails -- never average nothing into a baseline.
    sampled = _sample_evenly(candidate_frames, ENROLL_ENCODE_FRAMES)
    encodings = [e for e in (ml_signals.compute_encoding(f) for f in sampled)
                 if e is not None]
    if not encodings:
        sessions.record_prompt_result(session, prompt, False, reaction_ms,
                                      prompt_index, attempt_number)
        return _finalize_response(False, "No single face detected for face match",
                                  session, prompt_index, phone)
    mean_enc = _mean_encoding(encodings)

    user = users_collection.find_one({"phone": phone}) if phone else None
    stored = user.get("face_encoding") if user else None

    if stored:
        # Already enrolled (e.g. "Redo verification"): match against the
        # PERSISTED baseline, which is never overwritten here -- so a different
        # person holding the phone cannot re-enroll their own face.
        reference = stored
    else:
        # First enrollment: nothing is persisted until the whole session
        # passes (_finalize_response -> _commit_enrollment_baseline). Within
        # the session each prompt is matched against the prompts already
        # passed, so swapping faces between prompts fails here.
        already_passed = session.setdefault("enroll_encodings", {})
        reference = _mean_encoding(list(already_passed.values())) if already_passed else None

    if reference is not None:
        distance = float(sessions.l2_distance(reference, mean_enc))
        face_match = bool(distance < sessions.IDENTITY_MAX_DISTANCE)
    else:
        # First prompt of a first enrollment: nothing to compare against yet.
        distance, face_match = None, True

    final_ok = bool(face_match and liveness_ok)

    if user is not None:
        users_collection.update_one({"phone": phone}, {"$push": {"liveness_sessions": {
            "prompt": prompt,
            "distance": distance,
            "face_match": face_match,
            "liveness_ok": liveness_ok,
            "ok": final_ok,
            "timestamp": datetime.utcnow(),
        }}})

    if not stored and final_ok:
        session["enroll_encodings"][prompt_index] = mean_enc

    sessions.record_prompt_result(session, prompt, final_ok, reaction_ms,
                                  prompt_index, attempt_number)

    detail = "Liveness and face match passed" if final_ok else "Face match failed"
    return _finalize_response(final_ok, detail, session, prompt_index, phone, extra={
        "distance": distance,
        "face_match": face_match,
        "liveness_ok": liveness_ok,
    })


def _mean_encoding(encodings):
    if not encodings:
        # A zero vector stored as a baseline would be a fail-open bug.
        raise ValueError("_mean_encoding called with no encodings")
    dim = len(encodings[0])
    sums = [0.0] * dim
    for enc in encodings:
        for i, v in enumerate(enc):
            sums[i] += v
    return [s / len(encodings) for s in sums]

# Frames encoded per enrollment prompt. dlib costs ~100-150 ms a frame, so
# encoding every captured frame would add seconds per prompt; 3 evenly spaced
# frames give a stable mean without that cost.
ENROLL_ENCODE_FRAMES = 3


def _sample_evenly(items, k):
    """Up to k items spread evenly across `items`, first and last included."""
    n = len(items)
    if n <= k:
        return list(items)
    if k == 1:
        return [items[n // 2]]
    # Integer floor division: exact, no float rounding-mode surprises
    # (round(4.5) == 4 in Python). i = k-1 still lands exactly on n-1.
    return [items[i * (n - 1) // (k - 1)] for i in range(k)]


def _commit_enrollment_baseline(session, phone):
    """Persist the enrollment baseline -- only once EVERY prompt in the session
    has passed. Called from _finalize_response at the last prompt, after the
    continuity/identity integrity check. Never overwrites an existing baseline.
    Returns True if a baseline was written."""
    passed = session.get("enroll_encodings") or {}
    if not phone or set(passed) != set(range(len(session["prompts"]))):
        return False
    consent = session.get("enrollment_consent")
    if not _consent_valid(consent):
        return False

    # Advisory behavioural profile from this (fully passed) session; None if
    # it cannot be built -- the face baseline is committed regardless.
    profile = _behavioral_profile_for(session, None)
    enrollment = {
        "face_encoding": _mean_encoding(list(passed.values())),
        "baseline": {"reaction": 0.4},
        **({"behavioral_profile": profile} if profile is not None else {}),
        "enrollment_consent": {
            "version": consent["version"],
            "consented_at": consent["consented_at"],
        },
    }
    user = users_collection.find_one({"phone": phone})
    if user is None:
        users_collection.insert_one({"phone": phone, "name": None, **enrollment})
    elif user.get("face_encoding"):
        return False
    else:
        users_collection.update_one({"phone": phone}, {"$set": enrollment})
    session["baseline_committed"] = True
    return True



def _compute_reaction_ms(prompt, landmarks_sequence, ts_sequence, reveal_shown_at):
    """First frame where validate_prompt would pass on the growing prefix,
    minus reveal_shown_at. Log only — never affects ok/liveness_ok."""
    if reveal_shown_at is None or not landmarks_sequence:
        return None

    for i in range(len(landmarks_sequence)):
        if cv_engine.validate_prompt(prompt, landmarks_sequence[: i + 1], ts_sequence[: i + 1]):
            reaction = ts_sequence[i] - reveal_shown_at
            print(f"REACTION: {reaction:.0f}ms for prompt={prompt}")
            return reaction

    return None


def _finalize_response(ok, detail, session, prompt_index, phone, extra=None):
    resp = {"ok": ok, "detail": detail}
    if extra:
        resp.update(extra)
    resp.setdefault("liveness_ok", ok)
    resp.setdefault("face_match", ok)

    if session is not None:
        flags = sessions.session_flags(session)
        resp["session"] = flags

        if sessions.is_last_prompt(session, prompt_index):
            summary = {
                "session_prompts": session["prompt_results"],
                "continuity_ok": flags["continuity_ok"],
                "identity_consistent": flags["identity_consistent"],
                "timestamp": datetime.utcnow(),
            }
            if phone:
                users_collection.update_one(
                    {"phone": phone},
                    {"$push": {"liveness_sessions": summary}},
                )
            print(f"SESSION FINALIZED: continuity_ok={flags['continuity_ok']}, "
                  f"identity_consistent={flags['identity_consistent']}")

            if not flags["continuity_ok"] or not flags["identity_consistent"]:
                resp["ok"] = False
                resp["detail"] = "session_integrity_failed"
            elif resp["ok"] and _commit_enrollment_baseline(session, phone):
                resp["detail"] = "Baseline enrolled"
            elif resp["ok"]:
                # Already enrolled and re-verified: behavioural data only.
                _append_behavioral_session(session, phone)

    return resp


def _join_face_check(frames, baseline, source="join", user_id=None, prompt=None):
    """Compare frames to the enrolled baseline. Used at join and, on a sample
    of the response frames, for every challenge -- same thresholds for both.

    `source` / `user_id` / `prompt` label the calibration-log rows (one per
    frame scored; written only when CALIBRATION_LOG=1). `prompt` is the
    challenge the frames answer, if any.

    Returns None when the face matches, else the failure detail:
      no_frames       no frames supplied
      multiple_faces  any examined frame shows more than one face
      face_mismatch   any frame scores below LOW_THRESHOLD, or fewer than
                      JOIN_MIN_MATCHING_FRAMES score >= HIGH_THRESHOLD
      no_face         no examined frame contained a single comparable face
    Only the first JOIN_MAX_FRAMES frames are examined.
    """
    frames = list(frames or [])[:escalation.JOIN_MAX_FRAMES]
    if not frames:
        return "no_frames"

    matched = mismatched = compared = multiple = 0
    for data in frames:
        result = ml_signals.score_frame(_decode_frame(data), baseline)
        calibration_log.log_score(source, user_id, result, prompt=prompt)
        if escalation.result_reason(result) == escalation.REASON_MULTIPLE_FACES:
            multiple += 1
        kind = escalation.classify(result) if result.get("score") is not None else None
        if kind is not None:
            compared += 1
            if kind == escalation.GOOD:
                matched += 1
            elif kind == escalation.BAD:
                mismatched += 1

    if multiple:
        return "multiple_faces"
    if compared == 0:
        return "no_face"
    if mismatched or matched < escalation.JOIN_MIN_MATCHING_FRAMES:
        return "face_mismatch"
    return None


# ── Join: one neutral refusal, attempt limit, occlusion step ─────────────────
# The person joining is never told WHICH check failed (gaze, face match or the
# occlusion prompt): every refusal is this one response. The reason goes to
# the server log and, for the occlusion prompt, to the calibration log.
JOIN_REFUSED_DETAIL = "verification_failed"
JOIN_REFUSED_MESSAGE = "Couldn't verify, try again"


def _join_refused(reason, member_id=None):
    logger.warning("Join refused for member %s: %s", member_id or "?", reason)
    return {"ok": False, "detail": JOIN_REFUSED_DETAIL, "message": JOIN_REFUSED_MESSAGE}


# phone -> {"attempts": [unix s], "cooldown_until": unix s}. In memory, like
# the call tokens; limits in escalation.py.
JOIN_ATTEMPTS = {}
_JOIN_ATTEMPTS_LOCK = threading.Lock()


def _check_join_cooldown(phone):
    """429 join_cooldown while this user is cooling down."""
    with _JOIN_ATTEMPTS_LOCK:
        record = JOIN_ATTEMPTS.get(phone)
        remaining = (record["cooldown_until"] - time.time()) if record else 0
    if remaining > 0:
        raise HTTPException(status_code=429, detail="join_cooldown",
                            headers={"Retry-After": str(math.ceil(remaining))})


def _record_join_attempt(phone):
    """Count one join attempt. The JOIN_MAX_ATTEMPTS-th within the window
    still runs, and starts the cooldown for the next one."""
    now = time.time()
    with _JOIN_ATTEMPTS_LOCK:
        record = JOIN_ATTEMPTS.setdefault(phone, {"attempts": [], "cooldown_until": 0.0})
        record["attempts"] = [t for t in record["attempts"]
                              if now - t < escalation.JOIN_ATTEMPT_WINDOW_SECONDS] + [now]
        if len(record["attempts"]) >= escalation.JOIN_MAX_ATTEMPTS:
            record["attempts"] = []
            record["cooldown_until"] = now + escalation.JOIN_COOLDOWN_SECONDS


def _clear_join_attempts(phone):
    """A fully passed join wipes the count (and any armed cooldown)."""
    with _JOIN_ATTEMPTS_LOCK:
        JOIN_ATTEMPTS.pop(phone, None)


# join_id -> the occlusion prompt issued after a passed gaze + face match,
# waiting for /call/join-occlusion. One-time: popped by the first answer.
JOIN_CHECKS = {}
_JOIN_CHECKS_LOCK = threading.Lock()
# Kept this long past the challenge deadline so a late answer is reported as
# a timeout rather than as an unknown id.
JOIN_CHECK_RETENTION_SECONDS = 60.0


def _evict_expired_join_checks():
    cutoff = time.time() - CHALLENGE_TIMEOUT_SECONDS - JOIN_CHECK_RETENTION_SECONDS
    with _JOIN_CHECKS_LOCK:
        for join_id in [j for j, c in JOIN_CHECKS.items() if c["issued_at"] < cutoff]:
            del JOIN_CHECKS[join_id]


def _issue_call_token(phone, user, member_id, tracker=None, last_occlusion_prompt=None):
    _evict_expired_call_tokens()
    call_token = uuid4().hex
    CALL_TOKENS[call_token] = {
        "phone": phone,
        "member_id": member_id,
        "name": user.get("name"),
        "room_id": None,
        "created": time.time(),
        # The face every monitor frame is compared against, fixed for the
        # life of this token.
        "baseline": list(user["face_encoding"]),
        # Escalation state lives on the call session, not on the monitor
        # socket, so a dropped/re-opened socket resumes where it left off
        # instead of silently restarting at green.
        "tracker": tracker or EscalationTracker(),
        "challenge_prompt": None,
        "challenge_started_at": None,
        "revoked": False,
        # The join's occlusion prompt, so the first in-call one differs.
        "last_occlusion_prompt": last_occlusion_prompt,
        # Advisory only (behavioural risk indicator); never a verdict input.
        "behavioral_baseline": _load_behavioral_baseline(phone),
    }
    return call_token


def _do_join_verify(phone, frames, gaze_session_id=None):
    """Step 1 of joining a call: gaze, then face match, then (step 2,
    /call/join-occlusion) one occlusion prompt.

    Refused with 429 join_cooldown while the caller is cooling down
    (escalation.JOIN_MAX_ATTEMPTS per JOIN_ATTEMPT_WINDOW_SECONDS). Then
    gated on a gaze-following check: gaze_session_id must name a gaze session
    (created via /enroll/gaze-challenge, then fully revealed + verified via
    /enroll/gaze-reveal + /enroll/gaze-verify) that has already passed every
    dot, and that no earlier join-verify has used: the session is claimed
    here, once, whatever the outcome (sessions.claim_gaze_session_for_join).
    Using another user's session is 403 and does not count as an attempt;
    anything past that does. Then the caller must be enrolled (404
    otherwise), and then `frames` must match the enrolled face
    (_join_face_check).

    Passed: one random occlusion prompt is issued ({"step": "occlusion",
    "join_id", "challenge"}), answered at /call/join-occlusion. With
    occlusion prompts disabled (OCCLUSION_CHALLENGES=0) the call token is
    issued straight away. Any failure is the one neutral refusal.

    Runs in the threadpool (the route is a plain `def`), so dlib here does
    not block the event loop.
    """
    _check_join_cooldown(phone)
    claimed = sessions.claim_gaze_session_for_join(gaze_session_id, phone)
    _record_join_attempt(phone)
    if not claimed:
        return _join_refused("gaze_check_failed")

    # A user who verified an OTP but never enrolled has a record with no
    # face_encoding — that is "not enrolled" just as much as no record.
    user = users_collection.find_one({"phone": phone})
    if user is None or not user.get("face_encoding"):
        raise HTTPException(status_code=404, detail="not_enrolled")

    member_id = ensure_member_id(user, phone)
    face_failure = _join_face_check(frames, user["face_encoding"], "join", member_id)
    if face_failure is not None:
        return _join_refused(face_failure, member_id)

    if not OCCLUSION_CHALLENGES_ENABLED:
        _clear_join_attempts(phone)
        return {"ok": True, "call_token": _issue_call_token(phone, user, member_id)}

    _evict_expired_join_checks()
    prompt = random.choice(list(OCCLUSION_PROMPTS))
    join_id = uuid4().hex
    with _JOIN_CHECKS_LOCK:
        JOIN_CHECKS[join_id] = {
            "phone": phone,
            "member_id": member_id,
            "prompt": prompt,
            "issued_at": time.time(),
            "baseline": list(user["face_encoding"]),
        }
    return {
        "ok": True,
        "step": "occlusion",
        "join_id": join_id,
        "challenge": challenge_message(prompt, reason="join"),
    }


def _do_join_occlusion(phone, join_id, frames):
    """Step 2 of joining: the answer to the join's occlusion prompt.

    Evaluated exactly like an in-call occlusion challenge
    (_evaluate_occlusion_challenge: the evaluator must see the region
    covered and released, and only frames with NO hand in view are
    face-matched). The deadline is CHALLENGE_TIMEOUT_SECONDS from when
    join-verify issued the prompt; a later answer is a timeout. One row goes
    to the calibration log (source "join").

      passed                    call token, green; attempt count cleared
      failed, "yellow_flag"     call token whose badge starts yellow and
                                flagged "re-check failed" to the room
      failed, "red"             the neutral refusal

    The response never says which of these happened beyond "you're in" or
    the refusal. A join_id belonging to another user raises
    SessionOwnershipError (403) without consuming it.
    """
    with _JOIN_CHECKS_LOCK:
        check = JOIN_CHECKS.get(join_id)
        if check is not None and check["phone"] != phone:
            raise sessions.SessionOwnershipError()
        JOIN_CHECKS.pop(join_id, None)
    if check is None:
        return _join_refused("unknown_join_check")

    prompt, member_id = check["prompt"], check["member_id"]
    if time.time() - check["issued_at"] > CHALLENGE_TIMEOUT_SECONDS:
        detail = "timeout"
    else:
        detail = _evaluate_occlusion_challenge(
            prompt, list(frames or [])[:CHALLENGE_MAX_FRAMES], check["baseline"],
            member_id, source="join",
        )
    calibration_log.log_challenge_result("join", member_id, prompt, detail)

    user = users_collection.find_one({"phone": phone})
    if user is None or not user.get("face_encoding"):
        return _join_refused("not_enrolled", member_id)

    if detail == CHALLENGE_PASSED:
        _clear_join_attempts(phone)
        token = _issue_call_token(phone, user, member_id, last_occlusion_prompt=prompt)
        return {"ok": True, "call_token": token}

    if escalation.OCCLUSION_FAILURE_ACTION == escalation.OCCLUSION_FAILURE_YELLOW_FLAG:
        logger.warning("Join occlusion check failed for member %s (%s): joining yellow, flagged",
                    member_id, detail)
        tracker = EscalationTracker()
        tracker.join_check_failed()
        token = _issue_call_token(phone, user, member_id, tracker=tracker,
                                  last_occlusion_prompt=prompt)
        return {"ok": True, "call_token": token}

    return _join_refused(f"occlusion:{detail}", member_id)


def _do_gaze_challenge(phone, dot_count):
    session_id, _session = sessions.create_gaze_session(phone=phone, dot_count=dot_count)
    return {"session_id": session_id, "dot_count": dot_count}


def _do_gaze_reveal(session_id, index, phone):
    session = sessions.SESSIONS.get(session_id)
    if session is not None:
        sessions.assert_owner(session, phone)
    return sessions.reveal_gaze(session_id, index)


def _do_gaze_verify(session_id, index, frames, timestamps, phone):
    """Runs `def` (threadpool) — decodes frames and runs the real gaze CV
    (cv_engine.estimate_gaze / check_gaze_at_target), never `async def`."""
    debug = _debug_metrics_enabled()
    session = sessions.SESSIONS.get(session_id)

    if not sessions.is_gaze_session(session) or sessions.is_expired(session):
        if debug:
            print(f"GAZE index={index} frames={len(frames)} decoded=0 faces=0 iris=0 "
                  f"target=? result=FAIL(invalid_session)")
        return {"ok": False, "detail": "invalid_session"}

    sessions.assert_owner(session, phone)

    last_targets = session["last_revealed_target"]
    if index < 0 or index >= len(last_targets):
        if debug:
            print(f"GAZE index={index} frames={len(frames)} decoded=0 faces=0 iris=0 "
                  f"target=? result=FAIL(invalid_index)")
        return {"ok": False, "detail": "invalid_index"}

    # Verify against the target most recently REVEALED for this index (not
    # a fixed pre-sampled one — see sessions.reveal_gaze()'s replay-
    # resistance re-roll), so a client that verifies before ever revealing
    # can't guess/replay a position that was never actually shown.
    if last_targets[index] is None:
        if debug:
            print(f"GAZE index={index} frames={len(frames)} decoded=0 faces=0 iris=0 "
                  f"target=? result=FAIL(not_revealed)")
        return {"ok": False, "detail": "not_revealed"}

    target_x, target_y = last_targets[index]

    if not frames:
        if debug:
            print(f"GAZE index={index} frames=0 decoded=0 faces=0 iris=0 "
                  f"target=({target_x:.4f},{target_y:.4f}) result=FAIL(no_frames)")
        return {"ok": False, "detail": "No frames received"}

    landmarks_sequence = []
    decoded_count = 0
    for i, dataurl in enumerate(frames):
        frame = _decode_frame(dataurl)
        if frame is None:
            if debug:
                print(f"GAZE[{index}] frame={i} decoded=False landmarks=None")
            continue
        decoded_count += 1

        landmarks = cv_engine.extract_landmarks(frame)
        if landmarks is not None:
            landmarks_sequence.append(landmarks)

        if debug:
            h, w = frame.shape[:2]
            if landmarks is None:
                print(f"GAZE[{index}] frame={i} decoded=True dims=({h}x{w}) landmarks=None")
            else:
                gx, gy = cv_engine.estimate_gaze(landmarks)
                print(f"GAZE[{index}] frame={i} decoded=True dims=({h}x{w}) "
                      f"landmarks={len(landmarks)} gaze=({gx:.4f},{gy:.4f})")

    gaze_detail = cv_engine.gaze_check_detail(landmarks_sequence, target_x, target_y)
    passed = gaze_detail["passed"]

    if debug:
        _log_gaze_debug_metrics(index, len(frames), decoded_count, landmarks_sequence,
                                 target_x, target_y, gaze_detail)

    sessions.record_gaze_result(session, index, passed)

    result_detail = "Gaze tracked to target" if passed else "Gaze did not track to target"
    return {"ok": passed, "detail": result_detail}


def get_call_session(call_token, include_revoked=False):
    """Return the call-token record if valid and unexpired, else None.

    A token revoked by a RED escalation is dead for every caller: the
    record is kept (so /call/monitor can tell "revoked" apart from
    "unknown" and answer 4403 rather than 4401) but only an explicit
    include_revoked=True will hand it back.
    """
    _evict_expired_call_tokens()
    record = CALL_TOKENS.get(call_token)
    if not record:
        return None
    if time.time() - record["created"] > CALL_TOKEN_TTL_SECONDS:
        return None
    if record.get("revoked") and not include_revoked:
        return None
    return record


def require_call_token(authorization: str = Header(None)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="missing_token")
    call_token = authorization.split(" ", 1)[1].strip()
    call_session = get_call_session(call_token)
    if call_session is None:
        raise HTTPException(status_code=401, detail="invalid_call_token")
    return call_session


def require_call_token_allow_revoked(authorization: str = Header(None)):
    """require_call_token, except that a REVOKED token still resolves.

    Only /call/me uses this: a client whose token was revoked needs to be told
    *why* it can no longer do anything, which a bare 401 cannot express.
    Unknown and expired tokens are still 401.
    """
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="missing_token")
    call_token = authorization.split(" ", 1)[1].strip()
    call_session = get_call_session(call_token, include_revoked=True)
    if call_session is None:
        raise HTTPException(status_code=401, detail="invalid_call_token")
    return call_session


# ════════════════════════════════════════════════════════════════════════════
# New contract routes (JWT-protected per spec)
# ════════════════════════════════════════════════════════════════════════════

@app.post("/auth/send-otp")
def auth_send_otp(request: SendOtpRequest):
    return _do_send_otp(request.phone, request.name)


@app.post("/auth/verify-otp")
def auth_verify_otp(request: VerifyOtpRequest):
    return _do_verify_otp(request.phone, request.otp)


@app.get("/enroll/challenge")
def enroll_challenge(payload: dict = Depends(require_auth)):
    return _do_challenge(payload["phone"])


@app.post("/enroll/consent")
def enroll_consent(request: EnrollmentConsentRequest, payload: dict = Depends(require_auth)):
    try:
        return _do_enrollment_consent(request.session_id, payload["phone"], request.consent)
    except sessions.SessionOwnershipError:
        raise HTTPException(status_code=403, detail="session_not_owned")


@app.get("/enroll/reveal")
def enroll_reveal(session_id: str = Query(...), index: int = Query(...),
                   payload: dict = Depends(require_auth)):
    try:
        return _do_reveal(session_id, index, payload["phone"])
    except sessions.SessionOwnershipError:
        raise HTTPException(status_code=403, detail="session_not_owned")


@app.post("/enroll/verify-prompt")
def enroll_verify_prompt(request: VerifyPromptRequest, payload: dict = Depends(require_auth)):
    _consume_http_frame_budget(f"jwt:{payload['phone']}",
                               len(request.frames) + len(request.monitor_frames))
    try:
        with _http_frame_processing_slot():
            return _do_verify_prompt(
                payload["phone"], request.session_id, request.prompt_index,
                request.frames, request.timestamps,
                request.monitor_frames, request.monitor_timestamps,
                request.reveal_shown_at,
            )
    except sessions.SessionOwnershipError:
        raise HTTPException(status_code=403, detail="session_not_owned")


@app.get("/enroll/gaze-challenge")
def enroll_gaze_challenge(dot_count: int = Query(sessions.GAZE_ENROLL_DOT_COUNT),
                           payload: dict = Depends(require_auth)):
    return _do_gaze_challenge(payload["phone"], dot_count)


@app.get("/enroll/gaze-reveal")
def enroll_gaze_reveal(session_id: str = Query(...), index: int = Query(...),
                        payload: dict = Depends(require_auth)):
    try:
        return _do_gaze_reveal(session_id, index, payload["phone"])
    except sessions.SessionOwnershipError:
        raise HTTPException(status_code=403, detail="session_not_owned")


@app.post("/enroll/gaze-verify")
def enroll_gaze_verify(request: GazeVerifyRequest, payload: dict = Depends(require_auth)):
    _consume_http_frame_budget(f"jwt:{payload['phone']}", len(request.frames))
    try:
        with _http_frame_processing_slot():
            return _do_gaze_verify(
                request.session_id, request.index, request.frames, request.timestamps,
                payload["phone"],
            )
    except sessions.SessionOwnershipError:
        raise HTTPException(status_code=403, detail="session_not_owned")


@app.post("/call/join-verify")
def call_join_verify(request: JoinVerifyRequest, payload: dict = Depends(require_auth)):
    _consume_http_frame_budget(f"jwt:{payload['phone']}", len(request.frames))
    try:
        with _http_frame_processing_slot():
            return _do_join_verify(payload["phone"], request.frames, request.gaze_session_id)
    except sessions.SessionOwnershipError:
        raise HTTPException(status_code=403, detail="session_not_owned")


@app.post("/call/join-occlusion")
def call_join_occlusion(request: JoinOcclusionRequest, payload: dict = Depends(require_auth)):
    _consume_http_frame_budget(f"jwt:{payload['phone']}", len(request.frames))
    try:
        with _http_frame_processing_slot():
            return _do_join_occlusion(payload["phone"], request.join_id, request.frames)
    except sessions.SessionOwnershipError:
        raise HTTPException(status_code=403, detail="session_not_owned")


@app.get("/call/me")
def call_me(call_session: dict = Depends(require_call_token_allow_revoked)):
    """Everything a client needs to restore its own UI after a reload or a
    dropped socket, without waiting for the first status message.

    Revoked tokens answer 200 with revoked=true (not 401) so the client can
    say why it must re-verify.
    """
    tracker = _call_tracker(call_session)
    return {
        "name": call_session.get("name"),
        "phone_masked": rooms.mask_phone(call_session.get("phone")),
        "member_id": _member_id(call_session),
        "room_id": call_session.get("room_id"),
        "state": tracker.state,
        "score": call_session.get("last_score"),
        # True while a challenge is outstanding: either one has been issued and
        # is not yet resolved, or the tracker owes one (yellow was entered
        # while no socket was connected to send it).
        "challenge_pending": bool(call_session.get("challenge_prompt")) or tracker.challenge_pending,
        "flag": tracker.flag(),
        "revoked": bool(call_session.get("revoked")),
    }


@app.post("/call/rooms")
def create_call_room(call_session: dict = Depends(require_call_token)):
    room_id = rooms.create_room()
    rooms.join_room(room_id, _member_id(call_session),
                    call_session["phone"], call_session["name"])
    call_session["room_id"] = room_id
    return {"room_id": room_id}


@app.post("/call/rooms/{room_id}/join")
def join_call_room(room_id: str, call_session: dict = Depends(require_call_token)):
    try:
        rooms.join_room(room_id, _member_id(call_session),
                        call_session["phone"], call_session["name"])
    except rooms.RoomNotFoundError:
        raise HTTPException(status_code=404, detail="room_not_found")
    call_session["room_id"] = room_id
    return {"room_id": room_id, "members": rooms.snapshot(room_id)}


@app.post("/call/rooms/{room_id}/leave")
def leave_call_room(room_id: str, call_session: dict = Depends(require_call_token)):
    """Idempotent: leaving an unknown room, or one you were never in, is a
    success. A client tearing down a call should never have to care which."""
    try:
        rooms.leave_room(room_id, _member_id(call_session))
    except rooms.RoomNotFoundError:
        pass
    if call_session.get("room_id") == room_id:
        call_session["room_id"] = None
    return {"ok": True}


# ── LiveKit: media only ──────────────────────────────────────────────────────
# LiveKit carries audio/video between the participants. Verification never
# depends on it: the monitor socket, scoring and escalation run exactly as
# without it. The participant identity in LiveKit is the DeepShield member_id,
# so each video tile maps to that member's state from member_update.
LIVEKIT_TOKEN_TTL_SECONDS = 300
# Server-to-server URL of the LiveKit API, used only to remove a member whose
# call token went red: LIVEKIT_API_URL (e.g. http://127.0.0.1:7880 for a
# local server), or https://<project>.livekit.cloud derived from a LiveKit
# Cloud LIVEKIT_URL (config.py). Without one a revoked member's client is
# told to leave, but the server cannot force it.
LIVEKIT_API_URL = settings.livekit_api_url
_LIVEKIT_TASKS = set()


async def _remove_from_livekit(room_id, member_id):
    if not (room_id and LIVEKIT_API_URL and settings.livekit_api_key
            and settings.livekit_api_secret):
        return
    client = None
    try:
        client = livekit_api.LiveKitAPI(
            LIVEKIT_API_URL, settings.livekit_api_key, settings.livekit_api_secret,
        )
        await client.room.remove_participant(
            livekit_api.RoomParticipantIdentity(room=room_id, identity=member_id)
        )
        logger.info("Removed revoked member %s from LiveKit room %s.", member_id, room_id)
    except Exception as exc:
        logger.warning("LiveKit removal failed for %s (%s).", member_id, type(exc).__name__)
    finally:
        if client is not None:
            try:
                await client.aclose()
            except Exception:
                pass


def _schedule_livekit_removal(room_id, member_id):
    """Fire-and-forget: a red verdict never waits on the media server."""
    try:
        task = asyncio.get_running_loop().create_task(_remove_from_livekit(room_id, member_id))
    except RuntimeError:
        return
    _LIVEKIT_TASKS.add(task)
    task.add_done_callback(_LIVEKIT_TASKS.discard)


@app.post("/call/rooms/{room_id}/livekit-token")
def create_livekit_room_token(room_id: str, call_session: dict = Depends(require_call_token)):
    """A short-lived LiveKit access token for this room (from
    deepshield-updates). Identity = the caller's DeepShield member_id; may
    publish camera + microphone and subscribe; no data channel, no admin."""
    room = rooms.get_room(room_id)
    if room is None:
        raise HTTPException(status_code=404, detail="room_not_found")

    member_id = _member_id(call_session)
    if call_session.get("room_id") != room_id or member_id not in room["members"]:
        raise HTTPException(status_code=403, detail="not_room_member")

    if not (settings.livekit_url and settings.livekit_api_key and settings.livekit_api_secret):
        raise HTTPException(status_code=503, detail="livekit_not_configured")

    member = room["members"][member_id]
    token = (
        livekit_api.AccessToken(settings.livekit_api_key, settings.livekit_api_secret)
        .with_identity(member_id)
        .with_name(member.get("name") or call_session.get("name") or member_id)
        .with_ttl(timedelta(seconds=LIVEKIT_TOKEN_TTL_SECONDS))
        .with_grants(
            livekit_api.VideoGrants(
                room=room_id,
                room_join=True,
                room_create=False,
                room_list=False,
                room_record=False,
                room_admin=False,
                ingress_admin=False,
                can_publish=True,
                can_publish_sources=["camera", "microphone"],
                can_subscribe=True,
                can_publish_data=False,
                can_update_own_metadata=False,
            )
        )
        .to_jwt()
    )
    return {
        "server_url": settings.livekit_url,
        "token": token,
        "expires_in": LIVEKIT_TOKEN_TTL_SECONDS,
    }


# ── Re-check: one member asks the server to challenge another ────────────────
# The challenge goes privately to the target over their own monitor socket;
# the presser learns nothing but the target's resulting state (member_update).
RECHECK_COOLDOWN_SECONDS = float(os.getenv("RECHECK_COOLDOWN_SECONDS", "30"))
# (presser member_id, target member_id) -> time of the last accepted re-check.
_RECHECK_LAST = {}


def _live_call_session_for(member_id, room_id):
    """The newest live (unrevoked, unexpired) call session of `member_id`
    in `room_id`, or None."""
    _evict_expired_call_tokens()
    candidates = [
        record for record in CALL_TOKENS.values()
        if record.get("member_id") == member_id
        and record.get("room_id") == room_id
        and not record.get("revoked")
    ]
    return max(candidates, key=lambda r: r["created"], default=None)


@app.post("/call/rooms/{room_id}/members/{member_id}/recheck")
def recheck_member(room_id: str, member_id: str,
                   call_session: dict = Depends(require_call_token)):
    room = rooms.get_room(room_id)
    if room is None:
        raise HTTPException(status_code=404, detail="room_not_found")
    presser_id = _member_id(call_session)
    if call_session.get("room_id") != room_id or presser_id not in room["members"]:
        raise HTTPException(status_code=403, detail="not_room_member")
    if member_id == presser_id:
        raise HTTPException(status_code=400, detail="cannot_recheck_self")
    member = room["members"].get(member_id)
    if member is None:
        raise HTTPException(status_code=404, detail="member_not_found")

    target = _live_call_session_for(member_id, room_id)
    if target is None or member.get("ws") is None:
        raise HTTPException(status_code=409, detail="member_not_connected")
    tracker = _call_tracker(target)
    if (tracker.state == escalation.RED or tracker.challenge_pending
            or target.get("challenge_prompt") or target.get("recheck_requested")):
        raise HTTPException(status_code=409, detail="recheck_not_available")

    now = time.time()
    last = _RECHECK_LAST.get((presser_id, member_id))
    if last is not None and now - last < RECHECK_COOLDOWN_SECONDS:
        raise HTTPException(status_code=429, detail="recheck_cooldown",
                            headers={"Retry-After": str(int(RECHECK_COOLDOWN_SECONDS - (now - last)) + 1)})
    _RECHECK_LAST[(presser_id, member_id)] = now

    # Picked up by the target's /call/monitor loop within MONITOR_POLL_SECONDS.
    target["recheck_requested"] = True
    return {"ok": True}


@app.get("/call/rooms/{room_id}")
def get_call_room(room_id: str, call_session: dict = Depends(require_call_token)):
    room = rooms.get_room(room_id)
    if room is None:
        raise HTTPException(status_code=404, detail="room_not_found")
    if _member_id(call_session) not in room["members"]:
        raise HTTPException(status_code=403, detail="not_room_member")
    return {"room_id": room_id, "members": rooms.snapshot(room_id)}


# ════════════════════════════════════════════════════════════════════════════
# WebSockets
# ════════════════════════════════════════════════════════════════════════════

# Application close codes (docs/ws-protocol.md §2, §8) and the reason string
# a browser sees in CloseEvent.reason. Always sent AFTER accepting the
# socket: a close before the handshake reaches a browser as a failed HTTP
# upgrade, i.e. an abnormal 1006 with no code and no reason, so the client
# could not tell "session expired" from "verification failed" from a network
# blip.
WS_CLOSE_REASONS = {
    4401: "session_expired",
    4403: "verification_failed",
    4409: "not_in_room",
}


async def _close_ws(websocket, code):
    await websocket.close(code=code, reason=WS_CLOSE_REASONS[code])


async def _reject_ws(websocket, code):
    """Refuse a call socket in a way the browser can read: accept, then
    close with the documented code and reason."""
    await websocket.accept()
    await _close_ws(websocket, code)


# room_id -> list of {"ws", "member_id"} currently connected to /call/signal.
# Keyed by ROOM, not by call token: the two people in a call hold two
# different call tokens, so token-keyed groups could never reach each other.
SIGNAL_ROOMS = {}


def _prune_signal_rooms():
    """Drop signalling groups whose room no longer exists.

    A group is not discarded when its last peer disconnects -- the group is
    the room, and a peer that reconnects must land back in the same one. This
    only clears groups for rooms that have actually been evicted, so the map
    cannot grow without bound.
    """
    for room_id in [r for r in SIGNAL_ROOMS if rooms.get_room(r) is None]:
        del SIGNAL_ROOMS[room_id]


def _member_id(call_session):
    """The call session's member id.

    Sessions minted by /call/join-verify always carry one; this also covers
    sessions built directly (tests, future call-token sources) by deriving a
    stable per-session id rather than letting them collide under None.
    """
    member_id = call_session.get("member_id")
    if not member_id:
        member_id = _new_member_id()
        call_session["member_id"] = member_id
    return member_id


def _member_update_message(member):
    """The member_update payload for a room member entry."""
    return {
        "type": "member_update",
        "member_id": member["member_id"],
        "name": member["name"],
        "phone_masked": member["phone_masked"],
        "state": member["state"],
        # "recheck_failed" after a yellow_flag occlusion failure, else null.
        "flag": member.get("flag"),
    }


def _own_member(call_session):
    """(room_id, room, member) for this call session, or (None, None, None)."""
    room_id = call_session.get("room_id")
    room = rooms.get_room(room_id) if room_id else None
    if room is None:
        return None, None, None
    return room_id, room, room["members"].get(_member_id(call_session))


async def _update_room_member(call_session, websocket, state):
    room_id, room, member = _own_member(call_session)
    if member is None or member["ws"] is not websocket:
        return
    flag = _call_tracker(call_session).flag()
    changed = member["state"] != state or member.get("flag") != flag
    member["state"] = state
    member["flag"] = flag
    member["last_seen"] = time.time()
    room["last_activity"] = member["last_seen"]
    if changed:
        await rooms.broadcast(room_id, _member_update_message(member),
                              exclude_member_id=member["member_id"])


async def _mark_room_member_offline(call_session, websocket):
    room_id, room, member = _own_member(call_session)
    if member is None or member["ws"] is not websocket:
        return
    member["state"] = "offline"
    member["ws"] = None
    member["last_seen"] = time.time()
    room["last_activity"] = member["last_seen"]
    await rooms.broadcast(room_id, _member_update_message(member),
                          exclude_member_id=member["member_id"])


def _call_tracker(call_session):
    """The call session's EscalationTracker, created on first use.

    Sessions minted by /call/join-verify always carry one; this also covers
    sessions built directly (tests, future call-token sources).
    """
    tracker = call_session.get("tracker")
    if tracker is None:
        tracker = EscalationTracker()
        call_session["tracker"] = tracker
    return tracker


def _clear_challenge(call_session):
    call_session["challenge_prompt"] = None
    call_session["challenge_started_at"] = None
    call_session["challenge_reason"] = None


def _select_challenge_prompt(call_session):
    """The prompt for a challenge about to be issued, on entering yellow or
    for a peer's re-check (including the re-check of a member flagged
    "re-check failed").

    An occlusion prompt whenever one is available -- occlusion challenges
    are enabled (OCCLUSION_CHALLENGES) -- never the member's previous
    occlusion prompt (the join's included); otherwise a random regular one.
    """
    if OCCLUSION_CHALLENGES_ENABLED:
        choices = [p for p in OCCLUSION_PROMPTS
                   if p != call_session.get("last_occlusion_prompt")] or list(OCCLUSION_PROMPTS)
        prompt = random.choice(choices)
        call_session["last_occlusion_prompt"] = prompt
        return prompt
    return random.choice(sessions.PROMPTS)


def _issue_challenge(call_session, tracker, reason="yellow"):
    """Record a new outstanding challenge on the call session and return the
    `challenge` message to send to (only) this member."""
    prompt = _select_challenge_prompt(call_session)
    call_session["challenge_prompt"] = prompt
    call_session["challenge_started_at"] = time.time()
    call_session["challenge_reason"] = reason
    return challenge_message(prompt, reason=reason)


def _expire_stale_challenge(call_session, tracker):
    """Resolve, as failed, a challenge whose deadline passed while the
    monitor socket was disconnected. Returns True if one was resolved."""
    started_at = call_session.get("challenge_started_at")
    if started_at is None or time.time() - started_at < CHALLENGE_TIMEOUT_SECONDS:
        return False
    tracker.challenge_response(False, challenge_kind(call_session.get("challenge_prompt")))
    _clear_challenge(call_session)
    return True


async def _broadcast_member_state(call_session, state):
    """Set this member's room state and tell the room, without requiring an
    owning socket (used when the call token is revoked and its socket dies)."""
    room_id, room, member = _own_member(call_session)
    if member is None:
        return
    member["state"] = state
    member["ws"] = None
    member["last_seen"] = time.time()
    room["last_activity"] = member["last_seen"]
    await rooms.broadcast(room_id, _member_update_message(member),
                          exclude_member_id=member["member_id"])


async def _revoke_call_session(call_session, websocket, score=None, signals=None, detail=None):
    """RED is terminal for a call token: the client gets a last red status,
    the room is told, the token is revoked (the record is kept so a
    reconnect can be answered 4403), and the socket is closed.

    Recovery is a fresh /call/join-verify -- new gaze gate, new token, new
    tracker starting at green.
    """
    message = {
        "type": "status",
        "state": escalation.RED,
        "score": score,
        "signals": signals,
    }
    if detail is not None:
        message["detail"] = detail
    await websocket.send_json(message)
    await _broadcast_member_state(call_session, escalation.RED)
    call_session["revoked"] = True
    _schedule_livekit_removal(call_session.get("room_id"), _member_id(call_session))
    await _close_ws(websocket, 4403)


def _debug_frame_result(debug_score):
    """A debug_score override in score_frame()'s shape. dlib is not run."""
    score = round(min(1.0, max(0.0, float(debug_score))), 4)
    return {
        "score": score,
        "signals": {"face_match": score, "face_distance": None,
                    "face_count": None, "reason": "debug"},
        "elapsed_ms": 0.0,
    }


def _score_monitor_frame(frame_data, baseline, debug_score=None):
    """Blocking: decode + dlib. Always called through run_in_threadpool."""
    if debug_score is not None:
        return _debug_frame_result(debug_score)
    return ml_signals.score_frame(_decode_frame(frame_data), baseline)


def _monitor_frame_work(frame_data, baseline, debug_score=None, want_landmarks=False):
    """Blocking: score one monitor frame (_score_monitor_frame) and, only for
    frames carrying behavioural metadata, also extract its face landmarks and
    a content hash for the advisory behavioural accumulator. Returns
    (result, landmarks_or_None, frame_hash_or_None)."""
    result = _score_monitor_frame(frame_data, baseline, debug_score)
    if not want_landmarks or debug_score is not None:
        return result, None, None
    frame = _decode_frame(frame_data)
    if frame is None:
        return result, None, None
    return (result, cv_engine.extract_landmarks(frame),
            hashlib.sha256(frame.tobytes()).hexdigest())


def _behavioral_metadata(msg):
    """Validate optional live-frame metadata; legacy frames return None."""
    frame_id = msg.get("frame_id")
    sequence = msg.get("frame_sequence")
    monotonic_timestamp = msg.get("monotonic_timestamp_ms")
    wall_clock_timestamp = msg.get("wall_clock_timestamp_ms")

    if frame_id is None and sequence is None and monotonic_timestamp is None:
        return None

    if not isinstance(frame_id, str) or not frame_id or len(frame_id) > 128:
        return {"ok": False, "reason": "invalid_frame_id"}
    if type(sequence) is not int or sequence < 0:
        return {"ok": False, "reason": "invalid_frame_sequence"}
    try:
        monotonic = float(monotonic_timestamp)
    except (TypeError, ValueError, OverflowError):
        return {"ok": False, "reason": "invalid_monotonic_timestamp"}
    if not math.isfinite(monotonic):
        return {"ok": False, "reason": "invalid_monotonic_timestamp"}
    if wall_clock_timestamp is not None:
        try:
            wall_clock = float(wall_clock_timestamp)
            if not math.isfinite(wall_clock):
                wall_clock = None
        except (TypeError, ValueError, OverflowError):
            wall_clock = None
    else:
        wall_clock = None
    return {
        "ok": True,
        "frame_id": frame_id,
        "frame_sequence": sequence,
        "monotonic_timestamp_ms": monotonic,
        "wall_clock_timestamp_ms": wall_clock,
    }


def _behavioral_risk_message(call_session):
    """Assess accumulated observations without touching escalation state."""
    baseline_load = call_session.get("behavioral_baseline")
    if not isinstance(baseline_load, dict):
        return {
            "type": "behavioral_risk",
            "status": "insufficient",
            "risk": None,
            "coverage": 0.0,
            "missing_features": [],
            "reason_codes": ["baseline_unavailable"],
        }
    if baseline_load.get("status") != "available":
        return {
            "type": "behavioral_risk",
            "status": "insufficient",
            "risk": None,
            "coverage": 0.0,
            "missing_features": [],
            "reason_codes": list(baseline_load.get("reason_codes") or [
                "baseline_unavailable"
            ]),
        }

    baseline_snapshot = baseline_load.get("snapshot")
    if not isinstance(baseline_snapshot, dict):
        return {
            "type": "behavioral_risk",
            "status": "insufficient",
            "risk": None,
            "coverage": 0.0,
            "missing_features": [],
            "reason_codes": ["baseline_unavailable"],
        }

    try:
        snapshot = sessions.snapshot_live_behavioral(call_session)
        result = assess_live_behaviour(
            {
                "version": baseline_snapshot["profile_version"],
                "status": "established",
                "baseline": {
                    "version": baseline_snapshot["baseline_version"],
                    "status": "established",
                    "features": baseline_snapshot["features"],
                    "consistency": baseline_snapshot["consistency"],
                },
            },
            snapshot["live_features"],
            snapshot["quality"],
        )
    except Exception as exc:
        logger.error(
            "Behavioural risk assessment failed (%s).",
            type(exc).__name__,
        )
        return {
            "type": "behavioral_risk",
            "status": "insufficient",
            "risk": None,
            "coverage": 0.0,
            "missing_features": [],
            "reason_codes": ["behavioral_assessment_error"],
        }

    return {
        "type": "behavioral_risk",
        "status": result["status"],
        "risk": result["risk"],
        "coverage": result["coverage"],
        "missing_features": result["missing_features"],
        "reason_codes": result["reason_codes"],
    }


CHALLENGE_PASSED = "passed"


def _evaluate_challenge(prompt, frames, baseline, user_id=None):
    """Blocking: decide a challenge_response. Returns CHALLENGE_PASSED or the
    reason it failed.

    Passes only if BOTH:
      * the action: MediaPipe on the response frames shows the active prompt;
      * the face: up to JOIN_MAX_FRAMES frames, sampled evenly across the
        response, pass _join_face_check (the join thresholds: enough
        confident matches, no definite mismatch, never two faces).

    Failure reasons, face first (an impostor is the more serious finding):
      no_challenge    no challenge was outstanding
      no_frames / no_face / multiple_faces / face_mismatch   (face check)
      action_failed   the face matched but the prompt was not performed
    """
    if not prompt:
        return "no_challenge"
    frames = list(frames or [])[:CHALLENGE_MAX_FRAMES]

    if prompt in OCCLUSION_PROMPTS:
        return _evaluate_occlusion_challenge(prompt, frames, baseline, user_id)

    face_failure = _join_face_check(
        _sample_evenly(frames, escalation.JOIN_MAX_FRAMES), baseline, "challenge", user_id,
        prompt,
    )

    landmarks_seq = []
    for data in frames:
        frame = _decode_frame(data)
        landmarks = cv_engine.extract_landmarks(frame) if frame is not None else None
        if landmarks is not None:
            landmarks_seq.append(landmarks)
    action_ok = bool(cv_engine.validate_prompt(prompt, landmarks_seq))

    if face_failure is not None:
        return face_failure
    if not action_ok:
        return "action_failed"
    return CHALLENGE_PASSED


def _evaluate_occlusion_challenge(prompt, frames, baseline, user_id=None, source="challenge"):
    """Blocking: an occlusion challenge passes only if BOTH:

      * the action: OcclusionChallengeEvaluator, fed the response frames in
        order (MediaPipe face mesh + hands + a lighting check per frame),
        sees the requested region covered and then released (or the hand
        sweep across the face);
      * the face: the frames where the face is fully visible -- face
        landmarks found and NO hand detected -- pass _join_face_check, the
        same rule as every other challenge. A face partly under a hand is
        never compared, so the occlusion itself cannot cause a mismatch.

    Same failure reasons, in the same order, as _evaluate_challenge.
    `source` labels the calibration rows: "challenge" in-call, "join" for
    the join check.
    """
    if not frames:
        return "no_frames"

    evaluator = OcclusionChallengeEvaluator(
        prompt,
        required_frames=OCCLUSION_REQUIRED_CONSECUTIVE_FRAMES,
        release_frames=OCCLUSION_RELEASE_CONSECUTIVE_FRAMES,
    )
    clear_frames = []
    for data in frames:
        frame = _decode_frame(data)
        if frame is None:
            evaluator.process_frame(None, None, quality_ok=False)
            continue
        face = cv_engine.extract_landmarks(frame)
        hands = cv_engine.extract_hand_landmarks(frame)
        evaluator.process_frame(face, hands, quality_ok=cv_engine.occlusion_frame_quality(frame))
        if face is not None and not hands:
            clear_frames.append(data)

    action_ok = evaluator.finish()["status"] == "passed"

    if not clear_frames:
        return "no_face"
    face_failure = _join_face_check(
        _sample_evenly(clear_frames, escalation.JOIN_MAX_FRAMES), baseline, source, user_id,
        prompt,
    )
    if face_failure is not None:
        return face_failure
    if not action_ok:
        return "action_failed"
    return CHALLENGE_PASSED


def _frame_timeout_result():
    """The score_frame()-shaped result the frame watchdog reports."""
    return {
        "score": None,
        "signals": {"face_match": None, "face_distance": None, "face_count": None,
                    "reason": escalation.REASON_FRAME_TIMEOUT},
    }


def _status_message(state, result=None, detail=None):
    message = {
        "type": "status",
        "state": state,
        "score": None if result is None else result.get("score"),
        "signals": None if result is None else result.get("signals"),
    }
    if detail is not None:
        message["detail"] = detail
    return message


@app.websocket("/call/monitor")
async def call_monitor(websocket: WebSocket, token: str = Query(...)):
    """Live per-frame monitoring during a call.

    Two tasks share the socket:

      * the READER receives messages. A `frame` goes into a single pending
        slot, replacing any frame that has not been scored yet (that older
        frame is dropped, unanswered). A `challenge_response` is evaluated
        in the threadpool and resolved. It also enforces challenge deadlines.
      * the SCORER takes the pending frame, runs ml_signals.score_frame()
        against the call's baseline in the threadpool, feeds the result to
        the call session's EscalationTracker and reports the status.

    So at most one frame is being scored and at most one is waiting, per
    socket: dlib never runs on the event loop, and a slow scorer drops
    frames rather than queueing them. All state changes and sends happen
    under one lock.

    The tracker belongs to the call token, so reconnecting with the same token
    resumes the existing state, any pending challenge, and its deadline -- a
    deadline that lapsed while disconnected is resolved as a failed challenge
    before the first status message goes out.

    Frame watchdog: the reader also checks, on its own timer, when this call
    token last received a `frame` (or a challenge_response). After
    escalation.FRAME_WATCHDOG_SECONDS with none, green is treated exactly like
    no face: yellow and the usual challenge. The clock belongs to the call
    token and starts at its first monitor connection, so reconnecting does not
    reset it.
    """
    call_session = get_call_session(token)
    if call_session is None:
        revoked = get_call_session(token, include_revoked=True)
        await _reject_ws(websocket, 4403 if revoked else 4401)
        return

    await websocket.accept()
    rate_principal = f"call:{_member_id(call_session)}"
    tracker = _call_tracker(call_session)
    # The watchdog clock starts at the token's first monitor connection.
    call_session.setdefault("last_frame_at", time.time())
    _expire_stale_challenge(call_session, tracker)
    room_id = call_session.get("room_id")
    baseline = call_session.get("baseline")

    if room_id:
        room = rooms.get_room(room_id)
        member = room["members"].get(_member_id(call_session)) if room else None
        if member is not None:
            member["ws"] = websocket
            member["state"] = tracker.state
            # e.g. "recheck_failed" from a yellow_flag join check.
            member["flag"] = tracker.flag()
            member["last_seen"] = time.time()
            room["last_activity"] = member["last_seen"]
            await websocket.send_json({
                "type": "room_snapshot",
                "room_id": room_id,
                "self_member_id": member["member_id"],
                "members": rooms.snapshot(room_id),
            })
            await rooms.broadcast(room_id, _member_update_message(member),
                                  exclude_member_id=member["member_id"])

    # A challenge whose deadline lapsed while disconnected has just resolved
    # to RED, which revokes the token exactly as it would mid-call.
    if tracker.state == escalation.RED:
        await _revoke_call_session(call_session, websocket)
        return

    # Opening status: green on a fresh connection, and wherever the call
    # session already stood on a reconnect.
    await websocket.send_json(_status_message(tracker.state))
    if call_session.get("challenge_prompt"):
        # Re-issued on reconnect: timeout_seconds is still the configured
        # window, and remaining_seconds is what is actually left of it, since
        # the deadline runs from when the challenge was first issued.
        await websocket.send_json(challenge_message(
            call_session["challenge_prompt"],
            started_at=call_session.get("challenge_started_at"),
            reason=call_session.get("challenge_reason") or "yellow",
        ))

    lock = asyncio.Lock()
    pending = {"msg": None}
    frame_ready = asyncio.Event()
    ended = {"value": False}

    async def end_red(result=None, detail=None):
        """Caller holds the lock. RED revokes the token and closes."""
        ended["value"] = True
        await _revoke_call_session(
            call_session, websocket,
            None if result is None else result.get("score"),
            None if result is None else result.get("signals"),
            detail=detail,
        )

    def advisory_behavioral(behavioral, landmarks, frame_hash):
        """Accumulate one frame's behavioural features and, at most every
        BEHAVIORAL_RISK_ASSESSMENT_INTERVAL_SECONDS, return a
        behavioral_risk message. Never raises; never changes state."""
        if behavioral is None:
            return None
        try:
            if behavioral["ok"]:
                sessions.process_live_behavioral_frame(
                    call_session, landmarks, behavioral["monotonic_timestamp_ms"],
                    frame_id=behavioral["frame_id"],
                    frame_sequence_index=behavioral["frame_sequence"],
                    frame_hash=frame_hash,
                )
            now = time.monotonic()
            last = call_session.get("behavioral_last_assessment_monotonic")
            if last is not None and now - last < BEHAVIORAL_RISK_ASSESSMENT_INTERVAL_SECONDS:
                return None
            call_session["behavioral_last_assessment_monotonic"] = now
            if not behavioral["ok"]:
                return {"type": "behavioral_risk", "status": "insufficient", "risk": None,
                        "coverage": 0.0, "missing_features": [],
                        "reason_codes": [behavioral["reason"]]}
            return _behavioral_risk_message(call_session)
        except Exception as exc:
            logger.warning("Behavioural indicator failed (%s).", type(exc).__name__)
            return None

    async def score_loop():
        while True:
            await frame_ready.wait()
            frame_ready.clear()
            msg, pending["msg"] = pending["msg"], None
            if msg is None:
                continue

            debug_score = None
            if _debug_metrics_enabled() and isinstance(msg.get("debug_score"), (int, float)):
                debug_score = msg["debug_score"]

            behavioral = _behavioral_metadata(msg)
            try:
                # Bounded worker pool shared by every socket: when all
                # MAX_CONCURRENT_FRAME_WORK slots are busy the frame is
                # dropped, like any frame the scorer cannot keep up with.
                result, landmarks, frame_hash = await run_bounded_frame_work(
                    _monitor_frame_work, msg.get("frame", ""), baseline, debug_score,
                    bool(behavioral and behavioral["ok"]),
                )
            except FrameProcessingBusy:
                call_session["frames_dropped"] = call_session.get("frames_dropped", 0) + 1
                continue
            if debug_score is None:
                await run_in_threadpool(
                    calibration_log.log_score, "monitor", _member_id(call_session), result,
                )

            async with lock:
                if ended["value"]:
                    return
                state = tracker.feed_score(result)
                call_session["last_score"] = result.get("score")

                if state == escalation.RED:
                    await end_red(result)
                    return

                await _update_room_member(call_session, websocket, state)
                await websocket.send_json(_status_message(state, result))

                # Advisory behavioural indicator: fed and reported AFTER the
                # verdict, and nothing it returns touches tracker or room.
                behavioral_message = advisory_behavioral(behavioral, landmarks, frame_hash)
                if behavioral_message is not None:
                    await websocket.send_json(behavioral_message)

                # A challenge is raised only on entering yellow (here) or by a
                # peer's re-check (start_recheck) -- never on a timer.
                if (state == escalation.YELLOW and tracker.challenge_pending and
                        call_session.get("challenge_prompt") is None):
                    await websocket.send_json(_issue_challenge(call_session, tracker))

    async def resolve_challenge(passed, detail):
        """Caller holds the lock. Returns True if the socket is finished.
        `detail` (why it passed/failed) goes out on the resulting status,
        and into the calibration log as one challenge_result row."""
        prompt = call_session.get("challenge_prompt")
        await run_in_threadpool(
            calibration_log.log_challenge_result,
            "challenge_result", _member_id(call_session), prompt, detail,
        )
        kind = challenge_kind(prompt)
        new_state = tracker.challenge_response(bool(passed), kind)
        _clear_challenge(call_session)
        # The client pauses its frames during a challenge; give it a full
        # watchdog window to resume after the result.
        call_session["last_frame_at"] = time.time()
        if new_state == escalation.RED:
            await end_red(detail=detail)
            return True
        await _update_room_member(call_session, websocket, new_state)
        await websocket.send_json(_status_message(new_state, detail=detail))
        return False

    async def start_recheck():
        """Act on a peer's re-check request (POST .../recheck), if any.
        Caller holds the lock. The challenge goes to this member only; the
        room sees nothing but the resulting state changes."""
        if not call_session.pop("recheck_requested", None):
            return
        if call_session.get("challenge_prompt") is not None:
            return
        if not tracker.request_recheck():
            return
        await _update_room_member(call_session, websocket, tracker.state)
        await websocket.send_json(_status_message(tracker.state))
        await websocket.send_json(_issue_challenge(call_session, tracker, reason="recheck"))

    def watchdog_remaining():
        """Seconds until the frame watchdog fires; None outside green."""
        if tracker.state != escalation.GREEN:
            return None
        return escalation.FRAME_WATCHDOG_SECONDS - (time.time() - call_session["last_frame_at"])

    async def check_frame_watchdog():
        """Caller holds the lock. No frame for FRAME_WATCHDOG_SECONDS while
        green: treated like no face (yellow + challenge, or red past the
        episode cap). Returns True if the socket is finished."""
        remaining = watchdog_remaining()
        if remaining is None or remaining > 0:
            return False
        state = tracker.frames_stalled()
        result = _frame_timeout_result()
        if state == escalation.RED:
            await end_red(result)
            return True
        await _update_room_member(call_session, websocket, state)
        await websocket.send_json(_status_message(state, result))
        if (state == escalation.YELLOW and tracker.challenge_pending and
                call_session.get("challenge_prompt") is None):
            await websocket.send_json(_issue_challenge(call_session, tracker))
        return False

    scorer = asyncio.create_task(score_loop())

    try:
        while True:
            if scorer.done():
                # The scorer only stops on RED or on an error; either way
                # this socket has nothing left to do.
                return
            if call_session.get("recheck_requested"):
                async with lock:
                    if ended["value"]:
                        return
                    await start_recheck()
            # Evaluated every pass, not only on a receive timeout, so a
            # stream of non-frame messages cannot hold the watchdog off.
            async with lock:
                if ended["value"]:
                    return
                if await check_frame_watchdog():
                    return
            waits = [MONITOR_POLL_SECONDS]
            started_at = call_session.get("challenge_started_at")
            if started_at is not None:
                waits.append(CHALLENGE_TIMEOUT_SECONDS - (time.time() - started_at))
            watchdog_left = watchdog_remaining()
            if watchdog_left is not None:
                waits.append(watchdog_left)
            wait = min(waits)

            try:
                if wait <= 0:
                    raise asyncio.TimeoutError
                msg = await asyncio.wait_for(
                    _receive_ws_json(websocket, rate_principal), timeout=wait,
                )
            except asyncio.TimeoutError:
                async with lock:
                    if ended["value"]:
                        return
                    started_at = call_session.get("challenge_started_at")
                    if (started_at is not None and
                            time.time() - started_at >= CHALLENGE_TIMEOUT_SECONDS):
                        if await resolve_challenge(False, "timeout"):
                            return
                continue

            if ended["value"]:
                return
            if msg is None:
                # Rejected by _receive_ws_json, which already sent the error.
                continue

            mtype = msg.get("type")

            if mtype in ("frame", "challenge_response"):
                call_session["last_frame_at"] = time.time()

            if mtype == "frame":
                if pending["msg"] is not None:
                    call_session["frames_dropped"] = call_session.get("frames_dropped", 0) + 1
                pending["msg"] = msg
                frame_ready.set()

            elif mtype == "challenge_response":
                active_prompt = call_session.get("challenge_prompt")
                asserted = msg.get("passed")

                # A client NEVER decides whether it passed its own liveness
                # challenge. `passed` is honoured only behind the same debug
                # gate as debug_score; in any other configuration the field is
                # ignored outright and the frames are what decide.
                if asserted is not None and _debug_metrics_enabled():
                    logger.warning("challenge_response.passed honoured (debug)")
                    passed = bool(asserted)
                    detail = "debug_passed" if passed else "debug_failed"
                else:
                    detail = await run_in_threadpool(
                        _evaluate_challenge, active_prompt, msg.get("frames") or [],
                        baseline, _member_id(call_session),
                    )
                    passed = detail == CHALLENGE_PASSED

                async with lock:
                    if ended["value"]:
                        return
                    if call_session.get("challenge_prompt") != active_prompt:
                        # Resolved (timed out) while the frames were being
                        # evaluated; this response answers nothing now.
                        await websocket.send_json(_status_message(tracker.state))
                        continue
                    if await resolve_challenge(passed, detail):
                        return

            else:
                async with lock:
                    await websocket.send_json({"type": "error", "detail": "unknown_message_type"})

    except WebSocketDisconnect:
        pass
    except Exception:
        if not ended["value"]:
            logger.exception("call_monitor reader failed")
    finally:
        scorer.cancel()
        try:
            await scorer
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.exception("call_monitor scorer failed")
        await _mark_room_member_offline(call_session, websocket)


@app.websocket("/call/signal")
async def call_signal(websocket: WebSocket, token: str = Query(...)):
    """WebRTC signalling relay (offer/answer/ICE), scoped to a room.

    Every message is forwarded verbatim to the other peers in the SAME ROOM
    with a server-set "from": <sender member_id>. A message carrying
    "to": <member_id> is delivered only to that peer. No media handling, and
    nothing else in the payload is read or rewritten.
    """
    call_session = get_call_session(token)
    if call_session is None:
        revoked = get_call_session(token, include_revoked=True)
        await _reject_ws(websocket, 4403 if revoked else 4401)
        return

    room_id = call_session.get("room_id")
    if not room_id:
        # Signalling is meaningless without a room to signal inside: the
        # caller must POST /call/rooms or /call/rooms/{id}/join first.
        await _reject_ws(websocket, 4409)
        return

    await websocket.accept()
    member_id = _member_id(call_session)
    rate_principal = f"call:{member_id}"
    _prune_signal_rooms()
    peers = SIGNAL_ROOMS.setdefault(room_id, [])
    entry = {"ws": websocket, "member_id": member_id}
    peers.append(entry)

    try:
        while True:
            msg = await _receive_ws_json(websocket, rate_principal)
            if msg is None:
                continue
            # "from" is server-set and overwrites anything the client sent.
            payload = {**msg, "from": member_id}
            target = msg.get("to")

            for peer in list(peers):
                if peer["ws"] is websocket:
                    continue
                if target and peer["member_id"] != target:
                    continue
                try:
                    await peer["ws"].send_json(payload)
                except Exception:
                    if peer in peers:
                        peers.remove(peer)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        if entry in peers:
            peers.remove(entry)
