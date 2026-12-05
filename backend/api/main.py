import base64 as _base64
import asyncio
from concurrent.futures import ThreadPoolExecutor, wait as wait_for_futures
from contextlib import contextmanager
from contextvars import ContextVar
import faulthandler
import hashlib
import inspect
import json
import logging
import math
import os
import re
from pathlib import Path
import random
import secrets
import time
from datetime import datetime, timedelta, timezone
from typing import Annotated, List, Optional
from uuid import uuid4

# Emit Python stacks if a native CV extension terminates the process.
if not faulthandler.is_enabled():
    faulthandler.enable(all_threads=True)

import cv2
import numpy as np
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from livekit import api as livekit_api
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StringConstraints,
    field_validator,
    model_validator,
)

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

from config import APP_ENV, settings
import appearance
import cv_engine
import log_hygiene
from phone_numbers import normalize_phone, normalize_phone_or_none
import ml_signals
import sessions
import rooms
import livekit_monitoring
from api.auth import (
    generate_otp,
    get_otp_name,
    get_otp_provider,
    is_otp_on_cooldown,
    store_twilio_verification,
    verify_otp,
)
from api.face_utils import FACE_TEMPLATE_PROVENANCE, FaceEncodingError, validate_face_encoding
from api.twilio_verify import (
    TwilioVerifyConfigurationError,
    TwilioVerifyProviderError,
    check_sms_verification,
    start_sms_verification,
)
from auth_jwt import TokenError, decode_token, issue_token
from database.mongo import (
    PyMongoError,
    provisional_evidence_collection,
    users_collection,
)
from escalation import EscalationTracker
from validators.landmarkUtils import (
    getEAR, getEyebrowRaise, getMouthOpening, getPitch, getSmileRatio, getYaw,
)
from validators.behavioralProfile import (
    BEHAVIORAL_MIN_BASELINE_SESSIONS,
    BEHAVIORAL_PROFILE_VERSION,
    build_behavioral_profile,
)
from validators.occlusionChallenge import (
    OCCLUSION_ACTION_GROUPS,
    OCCLUSION_PROMPTS,
    OcclusionChallengeEvaluator,
    EnrollmentOcclusionEvaluator,
)
from validators.promptMapping import (
    PROMPT_LABELS,
    SIMULTANEOUS_PROMPTS,
    TIME_BASED_PROMPTS,
)
from validators import thresholds as liveness_thresholds
from validators.thresholds import THRESHOLDS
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
    PROVISIONAL_EVIDENCE_TTL_SECONDS,
    FrameProcessingBusy,
    RateLimitExceeded,
    RequestBodyLimitMiddleware,
    SlidingWindowRateLimiter,
    frame_processing_slot,
    heartbeat_slot,
    rate_limiter,
    run_bounded_frame_work,
)
from provisional_evidence import (
    failure_code,
    list_participant_evidence,
    mark_session_verified,
    record_provisional_evidence,
)

logger = logging.getLogger("deepshield")
log_hygiene.install()
_ENROLLMENT_REQUEST_ID = ContextVar("enrollment_request_id", default="-")


@contextmanager
def _enrollment_stage(stage, **fields):
    request_id = _ENROLLMENT_REQUEST_ID.get()
    details = " ".join(f"{key}={value}" for key, value in fields.items())
    suffix = f" {details}" if details else ""
    started_at = time.perf_counter()
    logger.info(
        "Enrollment stage started id=%s stage=%s%s",
        request_id,
        stage,
        suffix,
    )
    try:
        yield
    except FaceEncodingError as exc:
        logger.warning(
            "Enrollment stage rejected id=%s stage=%s reason=%s "
            "duration_ms=%.1f%s",
            request_id,
            stage,
            str(exc),
            (time.perf_counter() - started_at) * 1000,
            suffix,
        )
        raise
    except Exception:
        logger.exception(
            "Enrollment stage failed id=%s stage=%s%s",
            request_id,
            stage,
            suffix,
        )
        raise
    else:
        logger.info(
            "Enrollment stage completed id=%s stage=%s duration_ms=%.1f%s",
            request_id,
            stage,
            (time.perf_counter() - started_at) * 1000,
            suffix,
        )

app = FastAPI()
app.add_middleware(RequestBodyLimitMiddleware)


@app.on_event("startup")
def start_dlib_encoder_process():
    ml_signals.warm_up()


@app.on_event("shutdown")
async def close_livekit_monitoring():
    await livekit_monitoring.livekit_monitoring.close()


@app.on_event("shutdown")
def stop_dlib_encoder_process():
    ml_signals.shutdown()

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

_REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9._-]{1,64}\Z")
_ENROLLMENT_DIAGNOSTIC_PATHS = {
    "/enroll/monitor",
    "/enroll/verify-prompt",
}


@app.middleware("http")
async def log_enrollment_request_lifecycle(request: Request, call_next):
    request_id = request.headers.get("x-request-id", "")
    if not _REQUEST_ID_PATTERN.fullmatch(request_id):
        request_id = uuid4().hex

    path = request.url.path
    is_enrollment_diagnostic = path in _ENROLLMENT_DIAGNOSTIC_PATHS
    started_at = time.perf_counter()
    context_token = _ENROLLMENT_REQUEST_ID.set(request_id)
    if is_enrollment_diagnostic:
        logger.info(
            "Enrollment request started id=%s method=%s path=%s",
            request_id,
            request.method,
            path,
        )

    try:
        try:
            response = await call_next(request)
        except Exception:
            if is_enrollment_diagnostic:
                logger.exception(
                    "Enrollment request raised id=%s method=%s path=%s",
                    request_id,
                    request.method,
                    path,
                )
            raise
    finally:
        _ENROLLMENT_REQUEST_ID.reset(context_token)

    response.headers["X-Request-ID"] = request_id
    if is_enrollment_diagnostic:
        duration_ms = (time.perf_counter() - started_at) * 1000
        logger.info(
            "Enrollment request completed id=%s method=%s path=%s "
            "status=%s duration_ms=%.1f",
            request_id,
            request.method,
            path,
            response.status_code,
            duration_ms,
        )
    return response

# ── Call tokens (in-memory, for /call/join-verify + /call/monitor) ─────────────
CALL_TOKENS = {}
CALL_TOKEN_TTL_SECONDS = 3600
LIVEKIT_TOKEN_TTL_SECONDS = 300
JOIN_VERIFY_MAX_FRAMES = 8
JOIN_FACE_MATCH_THRESHOLD = float(os.getenv(
    "JOIN_FACE_MATCH_THRESHOLD", str(sessions.IDENTITY_MAX_DISTANCE)
))
if sessions.FACE_MATCH_TEST_MODE:
    JOIN_FACE_MATCH_THRESHOLD = max(
        JOIN_FACE_MATCH_THRESHOLD,
        sessions.FACE_MATCH_TEST_MIN_DISTANCE,
    )
if not math.isfinite(JOIN_FACE_MATCH_THRESHOLD) or JOIN_FACE_MATCH_THRESHOLD <= 0:
    raise RuntimeError("JOIN_FACE_MATCH_THRESHOLD must be a finite positive number")
CHALLENGE_INTERVAL_SECONDS = float(os.getenv("CHALLENGE_INTERVAL_SECONDS", "120"))
CHALLENGE_TIMEOUT_SECONDS = float(os.getenv("CHALLENGE_TIMEOUT_SECONDS", "20"))
OCCLUSION_CAPTURE_SECONDS = float(os.getenv("OCCLUSION_CAPTURE_SECONDS", "8"))
OCCLUSION_REQUIRED_CONSECUTIVE_FRAMES = int(
    os.getenv("OCCLUSION_REQUIRED_CONSECUTIVE_FRAMES", "3")
)
OCCLUSION_RELEASE_CONSECUTIVE_FRAMES = int(
    os.getenv("OCCLUSION_RELEASE_CONSECUTIVE_FRAMES", "2")
)
if (
    not math.isfinite(OCCLUSION_CAPTURE_SECONDS)
    or OCCLUSION_CAPTURE_SECONDS <= 0
    or OCCLUSION_REQUIRED_CONSECUTIVE_FRAMES < 1
    or OCCLUSION_RELEASE_CONSECUTIVE_FRAMES < 1
):
    raise RuntimeError("Occlusion challenge settings must be positive")


def _evict_expired_call_tokens():
    now = time.time()
    expired_tokens = [
        token for token, record in CALL_TOKENS.items()
        if now - record["created"] > CALL_TOKEN_TTL_SECONDS
    ]
    for token in expired_tokens:
        del CALL_TOKENS[token]

DEFAULT_PROMPT_COUNT = 3
ENROLLMENT_CONSENT_VERSION = "deepshield-enrollment-v1"
DEFAULT_MAX_DURATION_MS = 6000

# Seconds a client should record for an in-call challenge prompt that the CV
# engine has no explicit duration for. THRESHOLDS (validators/thresholds.py)
# carries a "duration" in ms for the five time-based prompts only; every
# other prompt is a short discrete action. 4 s keeps the participant's video
# held for as short a time as possible (the outgoing video is frozen while a
# check runs); occlusion prompts keep their own OCCLUSION_CAPTURE_SECONDS.
DEFAULT_CHALLENGE_DURATION_SECONDS = float(
    os.getenv("CHALLENGE_CAPTURE_SECONDS", "4")
)
if not math.isfinite(DEFAULT_CHALLENGE_DURATION_SECONDS) or DEFAULT_CHALLENGE_DURATION_SECONDS <= 0:
    raise RuntimeError("CHALLENGE_CAPTURE_SECONDS must be a positive number")

# Facial prompts issued in calls: all of sessions.PROMPTS except those that
# cannot be done inside the capture window (ten blinks, a 5 s approach).
IN_CALL_EXCLUDED_PROMPTS = frozenset({"continuous_blink_5sec", "move_closer"})
IN_CALL_FACIAL_PROMPTS = [
    prompt for prompt in sessions.PROMPTS if prompt not in IN_CALL_EXCLUDED_PROMPTS
]
# DEEPSHIELD_DEMO_ACTIONS (see sessions._parse_demo_actions) limits in-call
# liveness prompts and their retries too. Occlusion checks are not affected:
# every third check is still an occlusion check.
if sessions.DEMO_ACTIONS:
    _demo_in_call = [p for p in IN_CALL_FACIAL_PROMPTS if p in sessions.DEMO_ACTIONS]
    if _demo_in_call:
        IN_CALL_FACIAL_PROMPTS = _demo_in_call
    else:
        logging.getLogger("deepshield.liveness").warning(
            "DEEPSHIELD_DEMO_ACTIONS lists no in-call facial prompt; "
            "in-call challenges use the full list"
        )

# A check gets this many attempts. A failed (or timed-out, or too poor to
# judge) attempt is followed at once by another with a different prompt;
# only the final attempt's outcome counts.
CHECK_MAX_ATTEMPTS = 2


def challenge_duration_seconds(prompt_key):
    """Capture duration, in seconds, for one challenge prompt.

    Single source of truth for clients: the CV engine's own THRESHOLDS
    duration where there is one, else DEFAULT_CHALLENGE_DURATION_SECONDS.
    """
    duration_ms = THRESHOLDS.get(prompt_key, {}).get("duration")
    if duration_ms:
        return round(duration_ms / 1000.0, 3)
    return DEFAULT_CHALLENGE_DURATION_SECONDS


def challenge_message(prompt_key, started_at=None, check_id=None, attempt=1):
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
        "check_id": check_id,
        "attempt": attempt,
        "max_attempts": CHECK_MAX_ATTEMPTS,
        "prompt": prompt_key,
        "timeout_seconds": CHALLENGE_TIMEOUT_SECONDS,
        "duration_seconds": challenge_duration_seconds(prompt_key),
        "remaining_seconds": round(remaining, 3),
    }


def occlusion_challenge_message(challenge, started_at=None):
    remaining = (
        CHALLENGE_TIMEOUT_SECONDS
        if started_at is None
        else max(0.0, CHALLENGE_TIMEOUT_SECONDS - (time.time() - started_at))
    )
    return {
        "type": "occlusion_challenge",
        "check_id": challenge.get("check_id", challenge["challenge_id"]),
        "attempt": challenge.get("attempt", 1),
        "max_attempts": CHECK_MAX_ATTEMPTS,
        "challenge_id": challenge["challenge_id"],
        "prompt": challenge["prompt"],
        "instruction": OCCLUSION_PROMPTS[challenge["prompt"]],
        "timeout_seconds": CHALLENGE_TIMEOUT_SECONDS,
        "duration_seconds": min(OCCLUSION_CAPTURE_SECONDS, CHALLENGE_TIMEOUT_SECONDS),
        "next_frame_sequence": (
            1
            if challenge["last_frame_sequence"] is None
            else challenge["last_frame_sequence"] + 1
        ),
        "remaining_seconds": round(remaining, 3),
    }


def _next_challenge_delay():
    return CHALLENGE_INTERVAL_SECONDS * random.uniform(0.75, 1.25)


def _select_live_challenge_prompt(call_session):
    """Choose from ordinary and occlusion prompts, forcing one every third issue."""
    opportunity = call_session.get("challenge_opportunities", 0) + 1
    call_session["challenge_opportunities"] = opportunity
    if opportunity % 3 == 0:
        selected = "occlusion"
    else:
        selected = random.choice(IN_CALL_FACIAL_PROMPTS)

    if selected == "occlusion" or selected in OCCLUSION_PROMPTS:
        alternatives = [
            prompt for prompt in OCCLUSION_PROMPTS
            if prompt != call_session.get("last_occlusion_prompt")
        ] or list(OCCLUSION_PROMPTS)
        prompt = (
            random.choice(alternatives)
            if selected == "occlusion" or selected == call_session.get("last_occlusion_prompt")
            else selected
        )
        call_session["last_occlusion_prompt"] = prompt
        return prompt
    return selected


def _prompt_family(prompt):
    """Prompts in one family ask for the same visible action: the occlusion
    action group, or a facial prompt without its _left/_right side (labels
    never name a side, so twins read the same)."""
    if prompt in OCCLUSION_ACTION_GROUPS:
        return f"occlusion:{OCCLUSION_ACTION_GROUPS[prompt]}"
    return re.sub(r"_(left|right)$", "", prompt)


def _select_retry_prompt(check):
    """A prompt of the same kind as the check's, from a family none of its
    attempts used, so a retry never repeats the action or its wording."""
    used = {_prompt_family(prompt) for prompt in check["prompts"]}
    pool = (
        list(OCCLUSION_PROMPTS)
        if check["kind"] == CHECK_KIND_OCCLUSION
        else IN_CALL_FACIAL_PROMPTS
    )
    candidates = [prompt for prompt in pool if _prompt_family(prompt) not in used]
    return random.choice(candidates or pool)


def _issue_live_challenge(call_session):
    """Issue the next attempt: the second attempt of the current check when
    one is due (retry_due), else the first attempt of a new check."""
    now = time.time()
    call_session["last_liveness_challenge_at"] = now
    call_session["last_liveness_challenge_status"] = "pending"
    check = call_session.get("check")
    if call_session.get("retry_due") and check is not None:
        prompt = _select_retry_prompt(check)
    else:
        prompt = _select_live_challenge_prompt(call_session)
        check = {
            "check_id": secrets.token_urlsafe(12),
            "kind": (
                CHECK_KIND_OCCLUSION if prompt in OCCLUSION_PROMPTS
                else CHECK_KIND_LIVENESS
            ),
            "attempt": 0,
            "prompts": [],
        }
        call_session["check"] = check
    call_session["retry_due"] = False
    check["attempt"] += 1
    check["prompts"].append(prompt)
    check["started_at"] = now
    check["deadline_at"] = now + CHALLENGE_TIMEOUT_SECONDS
    if prompt in OCCLUSION_PROMPTS:
        call_session["last_occlusion_prompt"] = prompt
        challenge = {
            "challenge_id": secrets.token_urlsafe(18),
            "check_id": check["check_id"],
            "attempt": check["attempt"],
            "prompt": prompt,
            "started_at": now,
            "evaluator": OcclusionChallengeEvaluator(
                prompt,
                required_frames=OCCLUSION_REQUIRED_CONSECUTIVE_FRAMES,
                release_frames=OCCLUSION_RELEASE_CONSECUTIVE_FRAMES,
            ),
            "frame_ids": set(),
            "frame_hashes": set(),
            "last_frame_sequence": None,
            "last_timestamp_ms": None,
        }
        call_session["occlusion_challenge"] = challenge
        return occlusion_challenge_message(challenge)

    call_session["challenge_prompt"] = prompt
    call_session["challenge_started_at"] = now
    return challenge_message(
        prompt, check_id=check["check_id"], attempt=check["attempt"],
    )


def _occlusion_frame_metadata(call_session, msg, frame):
    challenge = call_session.get("occlusion_challenge")
    if challenge is None or msg.get("challenge_id") != challenge["challenge_id"]:
        return None, "stale_or_unknown_challenge"
    frame_id = msg.get("frame_id")
    sequence = msg.get("frame_sequence")
    timestamp = msg.get("monotonic_timestamp_ms")
    if (
        not isinstance(frame_id, str)
        or not frame_id
        or len(frame_id) > 128
        or type(sequence) is not int
        or sequence < 0
        or frame is None
    ):
        return challenge, "invalid_frame_metadata"
    try:
        timestamp = float(timestamp)
    except (TypeError, ValueError, OverflowError):
        return challenge, "invalid_frame_metadata"
    if not math.isfinite(timestamp) or timestamp < 0:
        return challenge, "invalid_frame_metadata"
    content_hash = hashlib.sha256(frame.tobytes()).hexdigest()
    last_sequence = challenge["last_frame_sequence"]
    last_timestamp = challenge["last_timestamp_ms"]
    if (
        frame_id in challenge["frame_ids"]
        or content_hash in challenge["frame_hashes"]
        or last_sequence is not None and sequence <= last_sequence
        or last_timestamp is not None
        and (timestamp <= last_timestamp or timestamp - last_timestamp > 2000.0)
    ):
        return challenge, "replayed_or_out_of_order_frame"
    if len(challenge["frame_ids"]) >= 120:
        return challenge, "frame_limit_reached"
    challenge["frame_ids"].add(frame_id)
    challenge["frame_hashes"].add(content_hash)
    challenge["last_frame_sequence"] = sequence
    challenge["last_timestamp_ms"] = timestamp
    return challenge, None


def _finish_occlusion_challenge(call_session, timed_out=False):
    challenge = call_session.get("occlusion_challenge")
    if challenge is None:
        return None
    result = challenge["evaluator"].finish(timed_out=timed_out)
    _log_occlusion_attempt(call_session, challenge, result, timed_out)
    call_session["occlusion_challenge"] = None
    completed = call_session.setdefault("completed_occlusion_challenge_ids", [])
    completed.append(challenge["challenge_id"])
    del completed[:-32]

    attempt = (call_session.get("check") or {}).get("attempt", CHECK_MAX_ATTEMPTS)
    resolution = _resolve_check_attempt(
        call_session,
        "passed" if result["status"] == "passed"
        else "timed_out" if timed_out
        else "insufficient" if result["status"] == "insufficient_camera_quality"
        else "failed",
    )

    return {
        "type": "occlusion_result",
        "challenge_id": challenge["challenge_id"],
        "status": (
            "occlusion_verified"
            if result["status"] == "passed"
            else result["status"]
        ),
        "reason_code": result["reason_code"],
        "attempt": attempt,
        # false: another attempt, with a different action, follows at once.
        "final": resolution != CHECK_RETRY,
        "state": _call_tracker(call_session).state,
    }


def _log_occlusion_attempt(call_session, challenge, result, timed_out):
    """OCCLUSION_ATTEMPT: one line per in-call occlusion attempt with the
    per-frame evidence (codes: see OcclusionChallengeEvaluator), the
    region-overlap ratio per frame against the threshold, how many frames
    showed the face and a hand, and the reason."""
    evaluator = challenge["evaluator"]
    summary = (
        evaluator.log_summary() if hasattr(evaluator, "log_summary") else {}
    )
    elapsed_ms = (time.time() - challenge.get("started_at", time.time())) * 1000.0
    sessions.ACTION_LOGGER.info(
        "OCCLUSION_ATTEMPT member=%s check=%s attempt=%s prompt=%s result=%s "
        "reason=%s timed_out=%s elapsed_ms=%.0f frames=%s valid=%s invalid=%s "
        "face_visible=%s hand_frames=%s covered=%s covered_face_lost=%s "
        "max_run=%s required=%s release=%s threshold=%s initial_clear=%s "
        "busy_frames=%d codes=%s overlaps=%s",
        call_session.get("member_id") or "-",
        challenge.get("check_id") or "-",
        challenge.get("attempt", "-"),
        challenge.get("prompt"),
        {"passed": "PASS", "failed": "FAIL"}.get(result.get("status"), "INSUFFICIENT"),
        result.get("reason_code"),
        bool(timed_out),
        elapsed_ms,
        summary.get("frames", "-"),
        summary.get("valid", "-"),
        summary.get("invalid", "-"),
        summary.get("face_visible", "-"),
        summary.get("hand_frames", "-"),
        summary.get("covered", "-"),
        summary.get("covered_face_lost", "-"),
        summary.get("max_run", "-"),
        getattr(evaluator, "required_frames", "-"),
        getattr(evaluator, "release_frames", "-"),
        summary.get("threshold", "-"),
        summary.get("initial_clear", "-"),
        challenge.get("busy_frames", 0),
        summary.get("codes", "-"),
        summary.get("overlaps", "-"),
    )


def _expire_stale_occlusion_challenge(call_session):
    challenge = call_session.get("occlusion_challenge")
    if (
        challenge is None
        or time.time() - challenge["started_at"] < CHALLENGE_TIMEOUT_SECONDS
    ):
        return None
    return _finish_occlusion_challenge(call_session, timed_out=True)


# ── Auth dependency ──────────────────────────────────────────────────────────
def require_auth(authorization: str = Header(None)):
    """Validate the Bearer JWT, return its payload (contains 'phone')."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="missing_token")

    token = authorization.split(" ", 1)[1].strip()

    try:
        payload = decode_token(token)
    except TokenError as exc:
        raise HTTPException(status_code=401, detail=exc.reason)
    # A token issued before phone normalisation carries the number as typed
    # (10 digits or +91...): every lookup uses the canonical E.164 form.
    canonical = normalize_phone_or_none(payload.get("phone"))
    if canonical is not None:
        payload["phone"] = canonical
    return payload


# ── Request Models ────────────────────────────────────────────────────────────
class SendOtpRequest(BaseModel):
    phone: str
    name: str

    @field_validator("phone")
    @classmethod
    def validate_phone(cls, value):
        # One canonical form (E.164) whichever way the number was typed.
        return normalize_phone(value)


class VerifyOtpRequest(BaseModel):
    phone: str
    otp: str

    @field_validator("phone")
    @classmethod
    def validate_phone(cls, value):
        # One canonical form (E.164) whichever way the number was typed.
        return normalize_phone(value)


class EnrollmentConsentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str
    consent: StrictBool


FramePayload = Annotated[
    str,
    StringConstraints(max_length=MAX_ENCODED_FRAME_CHARS),
]


class SkipPromptRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str
    prompt_index: int


class VerifyPromptRequest(BaseModel):
    session_id: str
    prompt_index: int
    frames: List[FramePayload] = Field(
        default_factory=list, max_length=MAX_FRAMES_PER_REQUEST
    )
    timestamps: Optional[List[float]] = Field(
        default=None, max_length=MAX_FRAMES_PER_REQUEST
    )
    monotonic_timestamps: Optional[List[float]] = Field(
        default=None, max_length=MAX_FRAMES_PER_REQUEST
    )
    frame_ids: Optional[List[str]] = Field(
        default=None, max_length=MAX_FRAMES_PER_REQUEST
    )
    frame_indices: Optional[List[int]] = Field(
        default=None, max_length=MAX_FRAMES_PER_REQUEST
    )
    attempt_number: Optional[int] = None
    monitor_frames: List[FramePayload] = Field(
        default_factory=list, max_length=MAX_FRAMES_PER_REQUEST
    )
    monitor_timestamps: List[float] = Field(
        default_factory=list, max_length=MAX_FRAMES_PER_REQUEST
    )
    reveal_shown_at: Optional[float] = None
    # performance.now() on the client when the /enroll/reveal response
    # arrived; frame monotonic_timestamps are checked against it.
    reveal_received_monotonic_ms: Optional[float] = None

    @model_validator(mode="after")
    def validate_frame_metadata(self):
        frame_count = len(self.frames)
        if self.timestamps and len(self.timestamps) != frame_count:
            raise ValueError("frame_timestamp_length_mismatch")
        if (
            self.monotonic_timestamps is not None
            and len(self.monotonic_timestamps) != frame_count
        ):
            raise ValueError("monotonic_timestamp_length_mismatch")
        if (self.frame_ids is None) != (self.frame_indices is None):
            raise ValueError("frame_id_index_pair_required")
        if self.frame_ids is not None:
            if len(self.frame_ids) != frame_count:
                raise ValueError("frame_id_length_mismatch")
            if any(not frame_id or len(frame_id) > 128 for frame_id in self.frame_ids):
                raise ValueError("invalid_frame_id")
            if len(set(self.frame_ids)) != frame_count:
                raise ValueError("duplicate_frame_id_in_request")
        if self.frame_indices is not None:
            if self.frame_indices != list(range(frame_count)):
                raise ValueError("invalid_frame_sequence")
        if self.attempt_number is not None and self.attempt_number < 1:
            raise ValueError("invalid_attempt_number")
        return self


class EnrollmentMonitorFrameRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str
    frame: Optional[FramePayload] = None


class JoinVerifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    frames: List[FramePayload] = Field(
        default_factory=list, max_length=JOIN_VERIFY_MAX_FRAMES
    )
    # Session id of a gaze test (see /enroll/gaze-*, dot_count=2 for a call
    # join) that has already been fully revealed + verified. join-verify
    # can't itself run a live multi-round dot reveal inside one POST, so it
    # gates on a gaze session completed just beforehand via those endpoints.
    gaze_session_id: Optional[str] = None


class GazeVerifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str
    index: int
    frames: List[FramePayload] = Field(
        default_factory=list, max_length=MAX_FRAMES_PER_REQUEST
    )
    timestamps: List[float] = Field(
        default_factory=list, max_length=MAX_FRAMES_PER_REQUEST
    )
    # When the target dot appeared, on the same clock as `timestamps` (the
    # client's Date.now() ms). Required: frames before it (the client's centre
    # fixation dot) are the gaze baseline. Ordering and plausibility are
    # checked, and every rejection logged, by gaze_timing_rejection().
    target_shown_at: Optional[float] = None

    @model_validator(mode="after")
    def validate_frame_metadata(self):
        if self.timestamps and len(self.timestamps) != len(self.frames):
            raise ValueError("frame_timestamp_length_mismatch")
        if any(not math.isfinite(timestamp) for timestamp in self.timestamps):
            raise ValueError("invalid_frame_timestamp")
        if self.target_shown_at is not None and not math.isfinite(self.target_shown_at):
            raise ValueError("invalid_target_shown_at")
        return self


# ── Bounded JPEG/PNG decoding for all image-processing routes ────────────────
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


def _extract_occlusion_signals(frame):
    return (
        cv_engine.extract_landmarks(frame),
        cv_engine.extract_hand_landmarks(frame),
        cv_engine.occlusion_frame_quality(frame),
    )


def _process_challenge_response_images(dataurls):
    landmarks_sequence = []
    for dataurl in dataurls:
        frame = _decode_frame(dataurl)
        if frame is None:
            return None
        landmarks = cv_engine.extract_landmarks(frame)
        if landmarks is not None:
            landmarks_sequence.append(landmarks)
    return landmarks_sequence


def _consume_http_frame_budget(principal, frame_count):
    if frame_count > MAX_FRAMES_PER_REQUEST:
        raise HTTPException(status_code=413, detail="too_many_frames")
    try:
        rate_limiter.consume(
            principal,
            "frames",
            frame_count,
            MAX_FRAMES_PER_TOKEN_PER_MINUTE,
        )
    except RateLimitExceeded as exc:
        raise HTTPException(
            status_code=429,
            detail="frame_rate_limit_exceeded",
            headers={"Retry-After": "60"},
        ) from exc


@contextmanager
def _http_frame_processing_slot():
    try:
        with frame_processing_slot():
            yield
    except FrameProcessingBusy as exc:
        raise HTTPException(
            status_code=503,
            detail="frame_processing_busy",
            headers={"Retry-After": "1"},
        ) from exc


async def _receive_ws_json(websocket, principal):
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
        rate_limiter.consume(
            principal,
            "messages",
            1,
            MAX_MESSAGES_PER_TOKEN_PER_MINUTE,
        )
    except RateLimitExceeded:
        await websocket.send_json({"type": "error", "detail": "rate_limit_exceeded"})
        await websocket.close(code=1008, reason="rate_limit_exceeded")
        raise WebSocketDisconnect(1008)

    def reject_nonstandard_json_constant(value):
        raise ValueError(f"non-standard JSON constant: {value}")

    try:
        payload = json.loads(
            text,
            parse_constant=reject_nonstandard_json_constant,
        )
    except (ValueError, RecursionError):
        await websocket.send_json({"type": "error", "detail": "invalid_json"})
        return None
    if not isinstance(payload, dict):
        await websocket.send_json({"type": "error", "detail": "json_object_required"})
        return None

    message_type = payload.get("type")
    frame_payloads = []
    if message_type in {"frame", "occlusion_frame"}:
        frame_payloads = [payload.get("frame")]
    elif message_type == "challenge_response":
        frame_payloads = payload.get("frames") or []
        if not isinstance(frame_payloads, list):
            await websocket.send_json({"type": "error", "detail": "invalid_frames"})
            return None

    if len(frame_payloads) > MAX_FRAMES_PER_REQUEST:
        await websocket.send_json({"type": "error", "detail": "too_many_frames"})
        return None
    if any(
        not isinstance(frame, str)
        or not frame
        or len(frame) > MAX_ENCODED_FRAME_CHARS
        for frame in frame_payloads
    ):
        await websocket.send_json({"type": "error", "detail": "invalid_frame"})
        return None

    try:
        rate_limiter.consume(
            principal,
            "frames",
            len(frame_payloads),
            MAX_FRAMES_PER_TOKEN_PER_MINUTE,
        )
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
    instruction = PROMPT_LABELS.get(
        display_key,
        display_key.replace("_together", "").replace("_", " ").strip().capitalize(),
    )

    return {
        "id": index,
        "type": ptype,
        "instruction": instruction,
        "max_duration_ms": max_duration_ms,
    }


# ── Calibration logging (Section 2) ─────────────────────────────────────────
# Purely diagnostic: never affects validation behavior (cv_engine.validate_prompt
# is called separately and its result is what actually decides ok/liveness_ok).
# Default on in development so thresholds can be tuned against real cameras;
# DEBUG_METRICS=1/0 overrides explicitly in any environment.
def _debug_metrics_enabled():
    if (
        APP_ENV != "development"
        or os.getenv("APP_ENV", "production").strip().lower() != "development"
    ):
        return False
    env_val = os.getenv("DEBUG_METRICS")
    if env_val is not None:
        return env_val == "1"
    return True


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
              f"x_required={detail['x_required']} y_required={detail['y_required']} "
              f"outlier_frames={detail.get('outlier_frames', 0)} reason={detail['reason']}")
    else:
        print(f"GAZE[{index}] baseline=N/A (no landmarked frames) "
              f"target=({target_x:.4f},{target_y:.4f}) {mins} "
              f"tolerance={_GAZE_TOLERANCE_DEFAULT} reason={detail['reason']}")

    print(f"GAZE index={index} frames={num_frames} decoded={decoded_count} faces={faces} "
          f"iris={iris_frames} target=({target_x:.4f},{target_y:.4f}) result={'PASS' if passed else 'FAIL'}")


# ════════════════════════════════════════════════════════════════════════════
# Internal orchestration for the /auth, /enroll, and /call routes.
# ════════════════════════════════════════════════════════════════════════════

def _uses_twilio_sms():
    return (
        APP_ENV == "production"
        and os.getenv("APP_ENV", "production").strip().lower() == "production"
        and not liveness_thresholds.LIVENESS_TEST_MODE
    )


def _do_send_otp(phone, name):
    if not phone or not name:
        raise HTTPException(status_code=400, detail="phone and name are required")
    phone = _canonical_phone(phone)
    if is_otp_on_cooldown(phone):
        raise HTTPException(status_code=429, detail="otp_cooldown")

    if _uses_twilio_sms():
        try:
            start_sms_verification(phone)
        except TwilioVerifyConfigurationError as exc:
            logger.error("Twilio Verify is not configured (%s)", exc)
            raise HTTPException(
                status_code=503,
                detail="otp_provider_not_configured",
            ) from exc
        except TwilioVerifyProviderError as exc:
            logger.error(
                "Twilio Verify SMS send failed (status=%s, code=%s)",
                exc.status,
                exc.code,
            )
            if exc.status == 429:
                raise HTTPException(
                    status_code=429,
                    detail="otp_rate_limited",
                ) from exc
            raise HTTPException(
                status_code=502,
                detail="otp_delivery_failed",
            ) from exc

        store_twilio_verification(phone, name)
        return {"ok": True, "delivery_channel": "sms"}

    otp = generate_otp(phone, name)

    response = {"ok": True}
    if (
        APP_ENV == "development"
        and os.getenv("APP_ENV", "production").strip().lower() == "development"
    ):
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
    member_id) and later gains consented face and behavioral profiles after a
    complete enrollment. Attempt evidence lives in its separate collection.

    The display name is write-once. It is set from the first OTP that creates
    the record and never overwritten, so a later send-otp submitting a
    different name cannot rename an enrolled identity that other people in a
    call see. Returns the name now stored on the record, which is what the
    JWT and every call session carry -- never the newly submitted one.
    `phone` is stored in its canonical E.164 form (phone_numbers.py).
    """
    phone = _canonical_phone(phone)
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


def _canonical_phone(phone):
    try:
        return normalize_phone(phone)
    except ValueError:
        raise HTTPException(status_code=422, detail="invalid_phone") from None


def _do_verify_otp(phone, otp):
    if not phone or not otp:
        raise HTTPException(status_code=400, detail="phone and otp are required")
    phone = _canonical_phone(phone)

    # Read the name off the OTP record first — verify_otp() consumes it.
    name = get_otp_name(phone)

    verifier = (
        check_sms_verification
        if get_otp_provider(phone) == "twilio"
        else None
    )
    try:
        verified = verify_otp(phone, otp, external_verifier=verifier)
    except TwilioVerifyConfigurationError as exc:
        logger.error("Twilio Verify is not configured (%s)", exc)
        raise HTTPException(
            status_code=503,
            detail="otp_provider_not_configured",
        ) from exc
    except TwilioVerifyProviderError as exc:
        logger.error(
            "Twilio Verify check failed (status=%s, code=%s)",
            exc.status,
            exc.code,
        )
        if exc.status == 429:
            raise HTTPException(
                status_code=429,
                detail="otp_rate_limited",
            ) from exc
        raise HTTPException(
            status_code=502,
            detail="otp_verification_unavailable",
        ) from exc

    if not verified:
        raise HTTPException(status_code=401, detail="invalid_otp")

    name = _upsert_user(phone, name)
    token = issue_token(phone, name)
    return {"ok": True, "token": token}


def _do_challenge(phone):
    user = users_collection.find_one({"phone": phone})
    if user is None:
        raise HTTPException(status_code=404, detail="user_not_found")
    participant_id = ensure_member_id(user, phone)
    session_id, session = sessions.create_session(phone=phone, prompt_count=DEFAULT_PROMPT_COUNT)
    session["participant_id"] = participant_id
    # Actions are revealed one at a time by /enroll/reveal, never up front.
    return {
        "session_id": session_id,
        "prompt_count": len(session["prompts"]),
        "countdown_seconds": sessions.ACTION_COUNTDOWN_SECONDS,
        "response_window_ms": sessions.ACTION_RESPONSE_WINDOW_MS,
        "network_grace_ms": sessions.ACTION_NETWORK_GRACE_MS,
        "skip_allowed": _action_skip_allowed(),
        "evidence_retention_seconds": PROVISIONAL_EVIDENCE_TTL_SECONDS,
    }


def _do_enrollment_consent(session_id, phone, consent):
    session = sessions.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="invalid_session")
    sessions.assert_owner(session, phone)
    if consent is not True:
        raise HTTPException(status_code=400, detail="enrollment_consent_required")
    if session.get("profile_committed"):
        raise HTTPException(status_code=409, detail="enrollment_already_completed")

    existing = session.get("enrollment_consent")
    if existing is None:
        existing = {
            "version": ENROLLMENT_CONSENT_VERSION,
            "consented_at": datetime.now(timezone.utc),
        }
        session["enrollment_consent"] = existing
    return {"ok": True, "consented_at": existing["consented_at"]}


def _development_partial_enrollment_enabled():
    return (
        APP_ENV == "development"
        and os.getenv("APP_ENV", "production").strip().lower() == "development"
    )


def _identity_verification_summary(user):
    required_checks = DEFAULT_PROMPT_COUNT
    identity = user.get("identity_verification")
    checks_passed = 0
    identity_complete = False
    stored_count = None

    if isinstance(identity, dict):
        stored_count = identity.get("checks_passed")
        if type(stored_count) is int and stored_count >= 0:
            checks_passed = min(stored_count, required_checks)
        identity_complete = (
            identity.get("status") == "verified"
            and identity.get("checks_required") == required_checks
            and stored_count == required_checks
            and checks_passed == required_checks
            and isinstance(identity.get("verified_at"), datetime)
        )
    else:
        profile = user.get("behavioral_profile")
        history = (
            profile.get("enrollment_sessions", [])
            if isinstance(profile, dict) else []
        )
        if not isinstance(history, list):
            history = []
        for enrollment in history:
            summaries = (
                enrollment.get("prompt_summaries")
                if isinstance(enrollment, dict) else None
            )
            if not isinstance(summaries, list):
                continue
            passed_indexes = set()
            for summary in summaries:
                if not isinstance(summary, dict):
                    continue
                index = summary.get("prompt_index")
                attempt_number = summary.get("successful_attempt_number")
                if (
                    type(index) is int
                    and 0 <= index < required_checks
                    and type(attempt_number) is int
                    and attempt_number >= 1
                    and summary.get("status") == "passed"
                ):
                    passed_indexes.add(index)
            checks_passed = max(checks_passed, len(passed_indexes))
            if (
                len(summaries) == required_checks
                and passed_indexes == set(range(required_checks))
            ):
                identity_complete = True

    consent = user.get("enrollment_consent")
    consent_valid = (
        isinstance(consent, dict)
        and consent.get("version") == ENROLLMENT_CONSENT_VERSION
        and isinstance(consent.get("consented_at"), datetime)
    )
    try:
        validate_face_encoding(user.get("face_encoding"))
        face_encoding_valid = True
    except FaceEncodingError:
        face_encoding_valid = False

    development_partial_access = (
        _development_partial_enrollment_enabled()
        and consent_valid
        and face_encoding_valid
        and isinstance(identity, dict)
        and identity.get("status") == "incomplete"
        and identity.get("checks_required") == required_checks
        and type(stored_count) is int
        and 1 <= stored_count < required_checks
    )
    call_eligible = (
        consent_valid
        and face_encoding_valid
        and (identity_complete or development_partial_access)
    )

    return {
        "status": (
            "verified"
            if identity_complete and consent_valid and face_encoding_valid
            else "incomplete"
        ),
        "checks_passed": checks_passed,
        "checks_required": required_checks,
        "call_eligible": call_eligible,
        "call_checks_required": (
            1 if _development_partial_enrollment_enabled() else required_checks
        ),
        "development_partial_access": development_partial_access,
    }


def _behavioral_baseline_summary(user):
    profile = user.get("behavioral_profile")
    baseline = profile.get("baseline") if isinstance(profile, dict) else None
    profile_status = profile.get("status") if isinstance(profile, dict) else None
    baseline_status = baseline.get("status") if isinstance(baseline, dict) else None
    if (
        baseline_status not in {"provisional", "established"}
        or profile_status != baseline_status
    ):
        baseline_status = "not_started" if profile is None else "unavailable"

    eligible_count = (
        baseline.get("eligible_session_count")
        if isinstance(baseline, dict) else None
    )
    if type(eligible_count) is not int or eligible_count < 0:
        eligible_count = 0

    return {
        "status": baseline_status,
        "eligible_sessions": eligible_count,
        "required_sessions": BEHAVIORAL_MIN_BASELINE_SESSIONS,
    }


def _authenticated_member_id(phone):
    user = users_collection.find_one({"phone": phone})
    if user is None:
        raise HTTPException(status_code=404, detail="user_not_found")
    return ensure_member_id(user, phone)


def _do_reveal(session_id, index, phone):
    session = sessions.SESSIONS.get(session_id)
    if session is not None:
        sessions.assert_owner(session, phone)
    result = sessions.reveal(session_id, index)
    if result.get("prompt"):
        meta = _prompt_meta(result["prompt"], index)
        result["instruction"] = meta["instruction"]
        result["type"] = meta["type"]
        # The behavioral attempt number IS the reveal attempt number.
        result["next_attempt_number"] = result["attempt"]
    return result


def _action_skip_allowed():
    """Skip exists only for local development, never in production."""
    return (
        APP_ENV == "development"
        and os.getenv("APP_ENV", "production").strip().lower() == "development"
    )


def _action_timing_error(timing, frame_count, monotonic_timestamps, reveal_monotonic_ms):
    """Server-side response-window rules for one action attempt.

    - Submitted too late: the server received the verify more than the
      window plus ACTION_NETWORK_GRACE_MS after its own reveal time. This
      uses only the server clock, so it holds whatever the client claims.
    - Frames captured outside the window: every frame's monotonic time,
      relative to the client's monotonic time when the reveal arrived, must
      lie within [0, window] (+/- ACTION_CAPTURE_TOLERANCE_MS), and no frame
      may claim to be later than the server saw time pass since the reveal.
    """
    window = timing["window_ms"]
    tolerance = sessions.ACTION_CAPTURE_TOLERANCE_MS
    if timing["elapsed_ms"] > window + sessions.ACTION_NETWORK_GRACE_MS:
        return "response_window_expired"
    if (
        reveal_monotonic_ms is None
        or monotonic_timestamps is None
        or len(monotonic_timestamps) != frame_count
    ):
        return "capture_timing_required"
    offsets = [value - reveal_monotonic_ms for value in monotonic_timestamps]
    if any(not math.isfinite(offset) for offset in offsets):
        return "capture_timing_required"
    if offsets and (
        min(offsets) < -tolerance
        or max(offsets) > window + tolerance
        or max(offsets) > timing["elapsed_ms"] + tolerance
    ):
        return "frames_outside_response_window"
    return None


def _action_attempt_fields(session, index):
    attempts = session.get("action_attempts") or []
    used = attempts[index] if 0 <= index < len(attempts) else 0
    dead_reason = session.get("dead_reason")
    return {
        "attempt": used,
        "session_dead": dead_reason is not None,
        "dead_reason": dead_reason,
    }


def _log_action_attempt(session_id, session, index, attempt, ok, detail,
                        frame_count, elapsed_ms=None):
    sessions.ACTION_LOGGER.info(
        "ACTION_ATTEMPT session=%s index=%d attempt=%s action=%s result=%s "
        "detail=%s elapsed_ms=%s window_ms=%s frames=%d dead_reason=%s",
        sessions.gaze_session_tag(session_id),
        index,
        attempt if attempt is not None else "-",
        session["prompts"][index],
        "PASS" if ok else "FAIL",
        str(detail).replace(" ", "_"),
        _log_number(elapsed_ms),
        _log_number((session.get("action_window_ms") or [None] * (index + 1))[index]),
        frame_count,
        session.get("dead_reason") or "-",
    )


def _do_skip_prompt(session_id, index, phone):
    if not _action_skip_allowed():
        raise HTTPException(status_code=404, detail="not_found")
    session = sessions.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="invalid_session")
    sessions.assert_owner(session, phone)
    if not 0 <= index < len(session["prompts"]):
        raise HTTPException(status_code=400, detail="invalid_index")
    sessions.skip_action(session, index)
    sessions.ACTION_LOGGER.info(
        "ACTION_SKIP session=%s index=%d action=%s result=FAIL commit_blocked=%s",
        sessions.gaze_session_tag(session_id), index, session["prompts"][index],
        session["commit_blocked"],
    )
    return {"ok": False, "detail": "skipped", "commit_blocked": True}


def _validate_prompt_frame_metadata(
    frames,
    timestamps,
    monotonic_timestamps,
    frame_ids,
    frame_indices,
    attempt_number,
):
    frame_count = len(frames)
    if timestamps and len(timestamps) != frame_count:
        return "frame_timestamp_length_mismatch"
    if monotonic_timestamps is not None and len(monotonic_timestamps) != frame_count:
        return "monotonic_timestamp_length_mismatch"
    if (frame_ids is None) != (frame_indices is None):
        return "frame_id_index_pair_required"
    if frame_ids is not None:
        if len(frame_ids) != frame_count:
            return "frame_id_length_mismatch"
        if any(not frame_id or len(frame_id) > 128 for frame_id in frame_ids):
            return "invalid_frame_id"
        if len(set(frame_ids)) != frame_count:
            return "duplicate_frame_id_in_request"
    if frame_indices is not None and frame_indices != list(range(frame_count)):
        return "invalid_frame_sequence"
    if attempt_number is not None and (
        type(attempt_number) is not int or attempt_number < 1
    ):
        return "invalid_attempt_number"
    return None


# The heartbeat samples a face encoding at most this often.
MONITOR_IDENTITY_SAMPLE_INTERVAL_MS = 5000


def _second_face_ratio_env():
    raw = os.getenv("ENROLLMENT_SECOND_FACE_MIN_AREA_RATIO", "0.5")
    try:
        value = float(raw)
    except ValueError:
        raise RuntimeError("ENROLLMENT_SECOND_FACE_MIN_AREA_RATIO must be a number") from None
    if not math.isfinite(value) or not 0 < value <= 1:
        raise RuntimeError("ENROLLMENT_SECOND_FACE_MIN_AREA_RATIO must be in (0, 1]")
    return value


# Enrollment uses the PRIMARY (largest) face. A second face counts (the
# step fails as multiple_faces_detected) only when its box is at least this
# fraction of the primary face's area; anything smaller is a background
# false detection and is ignored (live: a genuine user alone in the room
# failed every action on multiple_faces_detected).
ENROLLMENT_SECOND_FACE_MIN_AREA_RATIO = _second_face_ratio_env()


def _enrollment_face(frame):
    """(primary face landmarks or None, face count as enrollment counts it,
    second face's area / primary's or None). The count is 2 only for a
    second face of at least ENROLLMENT_SECOND_FACE_MIN_AREA_RATIO."""
    landmarks, face_count, ratio = cv_engine.extract_primary_face(frame)
    if (
        face_count >= 2
        and ratio is not None
        and ratio < ENROLLMENT_SECOND_FACE_MIN_AREA_RATIO
    ):
        face_count = 1
    return landmarks, face_count, ratio


def _log_ratio(value):
    return "-" if value is None else f"{value:.3f}"


def _process_monitor_frame(session, frame, timestamp_ms):
    """MediaPipe on the heartbeat frame (face presence for continuity). Every
    MONITOR_IDENTITY_SAMPLE_INTERVAL_MS a single-face frame is also queued for
    a dlib identity sample at its MediaPipe box, on the face worker: the
    heartbeat never waits for dlib. Returns (face_present, face_count,
    sample_queued)."""
    if timestamp_ms is None:
        timestamp_ms = time.time() * 1000
    with _enrollment_stage("monitor.face_mesh"):
        landmarks, face_count, second_ratio = _enrollment_face(frame)
    session["last_monitor_second_face_ratio"] = second_ratio
    face_present = landmarks is not None
    box = (
        cv_engine.face_box(landmarks, frame.shape[1], frame.shape[0])
        if face_count == 1 else None
    )
    last_encoding_ts = session.get("last_monitor_encoding_ts")
    sample_queued = False
    if (
        box is not None
        # Only between prompts (mid-action frames are turned, blurred or
        # mouth-open) and only frames good enough for identity.
        and not sessions.step_in_progress(session)
        and _identity_frame_quality(
            [landmarks], [box], frame.shape[1] / frame.shape[0],
        )[0]["ok"]
        and not session.get("monitor_identity_pending")
        and (
            last_encoding_ts is None
            or timestamp_ms - last_encoding_ts >= MONITOR_IDENTITY_SAMPLE_INTERVAL_MS
        )
    ):
        session["monitor_identity_pending"] = True
        session["last_monitor_encoding_ts"] = timestamp_ms
        _FACE_WORK_EXECUTOR.submit(_monitor_identity_sample, session, frame.copy(), box)
        sample_queued = True

    with _enrollment_stage("monitor.continuity"):
        sessions.check_monitor_continuity(
            session, [timestamp_ms], [face_present], [face_count]
        )
    return face_present, face_count, sample_queued


def _monitor_identity_sample(session, frame, box):
    """Face worker: encode one heartbeat frame and fold it into the session's
    identity-consistency check (briefly under the session lock)."""
    try:
        ((_position, encoding, error),) = _encode_face_samples([(0, frame, box)])
        if encoding is None:
            sessions.ENROLL_LOGGER.info(
                "ENROLL_MONITOR_SAMPLE session=%s status=%s",
                sessions.gaze_session_tag(session.get("session_id")), error,
            )
            return
        with session["behavioral_lock"]:
            # A sample that does not match the session's references is
            # dropped (and logged), never stored: one bad heartbeat sample
            # must not fail every later step. The steps themselves are
            # identity-checked on their own frames.
            distance = sessions.identity_reference_distance(session, encoding)
            if distance is not None and distance >= sessions.IDENTITY_MAX_DISTANCE:
                sessions.ENROLL_LOGGER.info(
                    "ENROLL_MONITOR_SAMPLE session=%s status=face_mismatch "
                    "distance=%.4f threshold=%.2f stored=False",
                    sessions.gaze_session_tag(session.get("session_id")),
                    distance, sessions.IDENTITY_MAX_DISTANCE,
                )
                return
            monitor_encodings = session.setdefault("monitor_encodings", [])
            if len(monitor_encodings) >= 16:
                del monitor_encodings[0]
            monitor_encodings.append(encoding)
    except Exception:
        logger.exception("Enrollment monitor identity sample failed.")
    finally:
        session["monitor_identity_pending"] = False


def _do_enrollment_monitor_frame(phone, session_id, frame_data):
    # Continuity is about the client's heartbeat, so stamp the frame when it
    # arrives: time spent waiting for the session lock or the face encoder
    # behind a verify-prompt must not look like a camera gap.
    arrived_ms = time.time() * 1000
    session = sessions.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="invalid_session")
    sessions.assert_owner(session, phone)
    if session.get("profile_committed"):
        raise HTTPException(status_code=409, detail="enrollment_already_completed")
    consent = session.get("enrollment_consent")
    if (
        not isinstance(consent, dict)
        or consent.get("version") != ENROLLMENT_CONSENT_VERSION
        or not isinstance(consent.get("consented_at"), datetime)
    ):
        raise HTTPException(
            status_code=403, detail="enrollment_consent_required"
        )
    if not session.get("participant_id"):
        raise HTTPException(status_code=404, detail="user_not_found")
    if frame_data is None:
        with session["behavioral_lock"]:
            sessions.check_monitor_continuity(session, [arrived_ms], [False])
            sessions.mark_continuity_broken(session, "monitor_frame_missing")
        raise HTTPException(status_code=400, detail="monitor_frame_missing")

    # Heartbeats have their own frame budget and their own processing slots,
    # so step uploads never starve them. A heartbeat the server cannot
    # process right now still ARRIVED: it counts against the gap, never as
    # a missing face (sessions.note_unprocessed_heartbeat).
    try:
        _consume_http_frame_budget(f"jwt-heartbeat:{phone}", 1)
    except HTTPException:
        with session["behavioral_lock"]:
            sessions.note_unprocessed_heartbeat(session, arrived_ms)
        _log_monitor_skip(session_id, session, arrived_ms, "rate_limited")
        raise

    with heartbeat_slot() as acquired:
        if not acquired:
            previous_ts = session.get("last_monitor_ts")
            with session["behavioral_lock"]:
                sessions.note_unprocessed_heartbeat(session, arrived_ms)
            _log_monitor_skip(session_id, session, arrived_ms, "busy", previous_ts)
            return {
                "ok": True,
                "skipped": "busy",
                "face_present": None,
                "multiple_faces": None,
                **_monitor_session_state(session),
            }

        with _enrollment_stage("monitor.frame_decode"):
            frame = _decode_frame(frame_data)
        if frame is None:
            raise HTTPException(status_code=400, detail="invalid_frame")

        previous_ts = session.get("last_monitor_ts")
        lock_started = time.perf_counter()
        with session["behavioral_lock"]:
            lock_wait_ms = (time.perf_counter() - lock_started) * 1000
            with _enrollment_stage("monitor.frame_processing"):
                face_present, face_count, sample_queued = _process_monitor_frame(
                    session, frame, arrived_ms
                )
    state = _monitor_session_state(session)
    sessions.ENROLL_LOGGER.info(
        "ENROLL_MONITOR session=%s gap_ms=%s faces=%d second_face_ratio=%s "
        "face_present=%s no_face_streak=%d continuity_lost_ms=%.0f "
        "lock_wait_ms=%.0f processing_ms=%.0f identity_sample=%s "
        "continuity_ok=%s continuity_reason=%s dead_reason=%s",
        sessions.gaze_session_tag(session_id),
        "-" if previous_ts is None else f"{arrived_ms - previous_ts:.0f}",
        face_count,
        _log_ratio(session.get("last_monitor_second_face_ratio")),
        face_present,
        session.get("monitor_consecutive_no_face", 0),
        sessions.continuity_lost_ms(session),
        lock_wait_ms,
        time.time() * 1000 - arrived_ms,
        "queued" if sample_queued else "-",
        state["continuity_ok"],
        session.get("continuity_broken_reason") or "-",
        state["dead_reason"] or "-",
    )
    return {
        "ok": True,
        "face_present": face_present,
        # A second face large enough to count (see _enrollment_face), so
        # the client can ask the user to be alone in view at once.
        "multiple_faces": face_count >= 2,
        **state,
    }


def _monitor_session_state(session):
    """Continuity flags plus whether the session has ended (and why), so
    the client can stop and offer a fresh session at once."""
    dead_reason = session.get("dead_reason")
    return {
        **sessions.session_flags(session),
        "session_dead": dead_reason is not None,
        "dead_reason": dead_reason,
        "continuity_reason": session.get("continuity_broken_reason"),
        # Steps whose current attempt lost continuity (they will fail and
        # be retried with a new action), and the cumulative lost time.
        "continuity_lost_steps": [
            index for index, reason in enumerate(
                session.get("step_continuity_lost") or []
            ) if reason is not None
        ],
        "continuity_lost_ms": sessions.continuity_lost_ms(session),
    }


def _log_monitor_skip(session_id, session, arrived_ms, reason, previous_ts=None):
    sessions.ENROLL_LOGGER.info(
        "ENROLL_MONITOR session=%s gap_ms=%s skipped=%s counted_as=arrival_only "
        "continuity_ok=%s dead_reason=%s",
        sessions.gaze_session_tag(session_id),
        "-" if previous_ts is None else f"{arrived_ms - previous_ts:.0f}",
        reason,
        sessions.session_flags(session)["continuity_ok"],
        session.get("dead_reason") or "-",
    )


def _process_verify_prompt(
    phone, session_id, prompt_index, frames, timestamps,
    monitor_frames, monitor_timestamps, reveal_shown_at,
    monotonic_timestamps=None, frame_ids=None, frame_indices=None,
    attempt_number=None,
):
    """Runs `def` (threadpool) — this does frame decode + real CV work
    (cv_engine, Section 2) + stubbed ML work (ml_signals, Section 3),
    never `async def`."""
    session = sessions.get_session(session_id) if session_id else None

    if session_id is not None and session is None:
        return {"ok": False, "detail": "invalid_session"}

    if session is not None:
        sessions.assert_owner(session, phone)
        if prompt_index is None or not (0 <= prompt_index < len(session["prompts"])):
            return {"ok": False, "detail": "invalid_session"}
        if session.get("profile_committed"):
            return {"ok": False, "detail": "enrollment_already_completed"}
        consent = session.get("enrollment_consent")
        if (
            not isinstance(consent, dict)
            or consent.get("version") != ENROLLMENT_CONSENT_VERSION
            or not isinstance(consent.get("consented_at"), datetime)
        ):
            return {"ok": False, "detail": "enrollment_consent_required"}
        prompt = session["prompts"][prompt_index]
    else:
        return {"ok": False, "detail": "invalid_session"}

    timestamps = timestamps or []
    metadata_error = _validate_prompt_frame_metadata(
        frames,
        timestamps,
        monotonic_timestamps,
        frame_ids,
        frame_indices,
        attempt_number,
    )
    if metadata_error:
        return {"ok": False, "detail": metadata_error}

    sessions.begin_prompt_attempt(session, prompt_index)

    with session["behavioral_lock"]:
        try:
            attempt = sessions.begin_behavioral_attempt(
                session, session_id, prompt_index, attempt_number
            )
        except ValueError as exc:
            return {"ok": False, "detail": str(exc)}
    attempt_number_used = attempt["attempt_number"]
    attempt.setdefault("verification", {})

    def reject_attempt(detail):
        sessions.close_behavioral_attempt(session, attempt)
        return {"ok": False, "detail": detail}

    if not frames:
        return reject_attempt("No frames received")
    if len(frames) + len(monitor_frames) > MAX_FRAMES_PER_REQUEST:
        return reject_attempt("too_many_frames")
    decoded_frames = []
    try:
        for frame_index, dataurl in enumerate([*frames, *monitor_frames]):
            with _enrollment_stage(
                "verify_prompt.frame_decode",
                frame_index=frame_index,
                frame_count=len(frames) + len(monitor_frames),
            ):
                frame = _decode_frame(dataurl)
            if frame is None:
                return reject_attempt("invalid_frame")
            decoded_frames.append(frame)
    except Exception:
        sessions.close_behavioral_attempt(session, attempt)
        raise

    # ── Extract landmarks per frame via cv_engine (real MediaPipe now) ──────
    landmarks_sequence = []
    landmark_frames = []
    hands_sequence = []
    candidate_frames = []
    ts_sequence = []
    face_counts = []
    face_boxes = []
    second_face_ratios = []
    # The session's behavioral lock is held per frame only, around the
    # behavioral bookkeeping: holding it across ~40 MediaPipe calls blocked
    # /enroll/monitor for seconds and broke enrollment continuity.
    with session["behavioral_lock"]:
        # The resolution the landmarks are normalized against; stored with the
        # behavioral profile so live frames can be rescaled to this aspect.
        attempt["capture_resolution"] = {
            "width": int(decoded_frames[0].shape[1]),
            "height": int(decoded_frames[0].shape[0]),
        }
        effective_frame_indices = (
            frame_indices if frame_indices is not None
            else list(range(len(frames)))
        )
        effective_frame_ids = (
            frame_ids if frame_ids is not None
            else [
                f"{session_id}:{prompt_index}:{attempt['attempt_number']}:{idx}"
                for idx in range(len(frames))
            ]
        )
    try:
        for idx, frame in enumerate(decoded_frames[:len(frames)]):
            ts = timestamps[idx] if idx < len(timestamps) else idx * 150
            feature_ts = (
                monotonic_timestamps[idx]
                if monotonic_timestamps is not None else None
            )
            digest = hashlib.sha256()
            digest.update(np.asarray(frame.shape, dtype=np.int64).tobytes())
            digest.update(frame.tobytes())
            frame_hash = digest.hexdigest()
            with _enrollment_stage(
                "verify_prompt.face_mesh", frame_index=idx
            ):
                landmarks, face_count, second_ratio = _enrollment_face(frame)
            second_face_ratios.append(second_ratio)
            landmark_frames.append(landmarks)
            hands_sequence.append(
                cv_engine.extract_hand_landmarks(frame)
                if prompt == "occlusion" else []
            )
            face_counts.append(face_count)
            face_boxes.append(
                cv_engine.face_box(landmarks, frame.shape[1], frame.shape[0])
                if face_count == 1 else None
            )

            with session["behavioral_lock"], _enrollment_stage(
                "verify_prompt.behavioral_features", frame_index=idx
            ):
                sessions.record_behavioral_frame(
                    session,
                    attempt,
                    effective_frame_ids[idx],
                    effective_frame_indices[idx],
                    frame_hash,
                    landmarks,
                    feature_ts,
                )

            if landmarks is not None:
                landmarks_sequence.append(landmarks)
                candidate_frames.append(frame)
                ts_sequence.append(ts)
    finally:
        with session["behavioral_lock"]:
            sessions.close_behavioral_attempt(session, attempt)

    if len(landmarks_sequence) == 0:
        return {"ok": False, "detail": "No face landmarks detected"}

    if _debug_metrics_enabled():
        _log_debug_metrics(prompt, landmarks_sequence, ts_sequence)

    # ── Monitor-frame continuity + identity checks ─────────────────────────
    # Occlusion gets no blanket pass here: sessions.check_monitor_continuity
    # excuses a missing face only inside the occlusion's own response window.
    if monitor_frames:
        with session["behavioral_lock"]:
            for i, frame in enumerate(decoded_frames[len(frames):]):
                ts = monitor_timestamps[i] if i < len(monitor_timestamps) else None
                with _enrollment_stage(
                    "verify_prompt.monitor_frame", frame_index=i
                ):
                    _process_monitor_frame(session, frame, ts)

    frontal = _frontal_flags(landmark_frames)
    frame_times = (
        list(monotonic_timestamps)
        if monotonic_timestamps is not None and len(monotonic_timestamps) == len(face_counts)
        else [
            timestamps[idx] if idx < len(timestamps) else idx * 150
            for idx in range(len(face_counts))
        ]
    )
    # Head-turn / nod: a brief MediaPipe face loss at extreme pose is part of
    # doing the action. It is excused from the coverage rule, and identity is
    # then checked on the nearest frontal frames on both sides of the loss.
    excused_loss, face_loss_breaks = _excused_face_loss(
        prompt, face_counts, frame_times,
    )

    occlusion_evidence = None
    if prompt == "occlusion":
        occlusion_evidence = EnrollmentOcclusionEvaluator(
            required_frames=OCCLUSION_REQUIRED_CONSECUTIVE_FRAMES,
        ).evaluate(landmark_frames, hands_sequence, face_counts)
        liveness_ok = occlusion_evidence["passed"]
        liveness_detail = occlusion_evidence["reason_code"]
    else:
        with _enrollment_stage(
            "verify_prompt.prompt_evaluation",
            prompt_index=prompt_index,
            landmark_frames=len(landmarks_sequence),
        ):
            liveness_ok = cv_engine.validate_prompt(
                prompt, landmarks_sequence, ts_sequence
            )
        counted = len(face_counts) - len(excused_loss)
        single_face_fraction = (
            sum(face_count == 1 for face_count in face_counts) / counted
            if counted > 0 else 0.0
        )
        if single_face_fraction < ENROLLMENT_MIN_SINGLE_FACE_FRACTION:
            liveness_ok = False
            liveness_detail = "single_face_coverage_below_80_percent"
        else:
            liveness_detail = f"Liveness failed for prompt: {prompt}"
    attempt["verification"]["prompt_liveness_passed"] = bool(liveness_ok)

    with _enrollment_stage(
        "verify_prompt.reaction_calculation",
        prompt_index=prompt_index,
        landmark_frames=len(landmarks_sequence),
    ):
        reaction_ms = (
            None if prompt == "occlusion"
            else _compute_reaction_ms(
                prompt, landmarks_sequence, ts_sequence, reveal_shown_at
            )
        )

    # ── Face identity: dlib on identity-quality frames at MediaPipe's box ───
    # Same encoder path as gaze/join (no dlib detector), so enrollment
    # templates and join checks are comparable. Only near-frontal, still,
    # eyes-open, mouth-closed frames are encoded (_identity_frame_quality):
    # 3 evenly spaced, plus the nearest such frame on each side of a face-box
    # jump or excused face loss. A step with fewer than
    # ENROLL_IDENTITY_MIN_FRAMES of them skips its face check
    # (identity=insufficient_frames) instead of counting a mismatch; an
    # enrollment still needs ENROLLMENT_MIN_FACE_EVIDENCE_STEPS checked steps
    # to be saved. A step is judged by the median of its samples' distances.
    # dlib runs on the face worker, never under the session lock.
    seen_ratios = [ratio for ratio in second_face_ratios if ratio is not None]
    max_second_ratio = max(seen_ratios, default=None)
    ignored_second_faces = sum(
        1 for ratio, count in zip(second_face_ratios, face_counts)
        if ratio is not None and count == 1
    )
    frame_aspect = decoded_frames[0].shape[1] / decoded_frames[0].shape[0]
    quality = _identity_frame_quality(landmark_frames, face_boxes, frame_aspect)
    qualifying = sum(1 for item in quality if item["ok"])
    rejected = _rejected_summary(quality)
    encoded = []
    encodings = []
    positions = []
    skipped_identity = False
    try:
        if any(count >= 2 for count in face_counts):
            sessions.ENROLL_LOGGER.info(
                "ENROLL_MULTIPLE_FACES session=%s index=%d attempt=%s "
                "frames_with_second_face=%d max_second_face_ratio=%s "
                "min_ratio=%.2f",
                sessions.gaze_session_tag(session_id), prompt_index,
                attempt_number_used,
                sum(1 for count in face_counts if count >= 2),
                _log_ratio(max_second_ratio),
                ENROLLMENT_SECOND_FACE_MIN_AREA_RATIO,
            )
            raise FaceEncodingError("multiple_faces_detected")
        if not any(box is not None for box in face_boxes):
            raise FaceEncodingError("no_face_detected")
        identity_groups = None
        if prompt == "occlusion" and occlusion_evidence["passed"]:
            before_positions = [
                position for position in occlusion_evidence["before_indices"]
                if quality[position]["ok"]
            ]
            after_positions = [
                position for position in occlusion_evidence["after_indices"]
                if quality[position]["ok"]
            ]
            before_positions = [
                before_positions[position]
                for position in _evenly_spaced(
                    len(before_positions), ENROLLMENT_IDENTITY_SAMPLE_FRAMES,
                )
            ]
            after_positions = [
                after_positions[position]
                for position in _evenly_spaced(
                    len(after_positions), ENROLLMENT_IDENTITY_SAMPLE_FRAMES,
                )
            ]
            identity_groups = (before_positions, after_positions)
            positions = sorted(set(before_positions + after_positions))
            face_jumps = 0
            enough = (
                bool(before_positions) and bool(after_positions)
                and len(positions) >= ENROLL_IDENTITY_MIN_FRAMES
            )
        else:
            positions, face_jumps = _enrollment_identity_positions(
                quality, face_boxes, breaks=face_loss_breaks,
            )
            enough = len(positions) >= ENROLL_IDENTITY_MIN_FRAMES
        if not enough:
            skipped_identity = True
            positions = []
        dlib_ms = 0.0
        if positions:
            samples = [(p, decoded_frames[p], face_boxes[p]) for p in positions]
            dlib_started = time.perf_counter()
            with _enrollment_stage(
                "verify_prompt.face_encoding", sampled=len(samples),
            ):
                encoded = _FACE_WORK_EXECUTOR.submit(_encode_face_samples, samples).result()
            dlib_ms = (time.perf_counter() - dlib_started) * 1000
        failure = next((error for _p, _e, error in encoded if error), None)
        encodings = [encoding for _p, encoding, _error in encoded if encoding is not None]
        sessions.ENROLL_LOGGER.info(
            "ENROLL_FACE_SAMPLES session=%s index=%d attempt=%s frames=%d "
            "single_face_frames=%d frontal_frames=%d qualifying_frames=%d "
            "rejected=%s excused_face_loss=%d "
            "ignored_second_faces=%d max_second_face_ratio=%s "
            "sampled=%d face_jumps=%d max_samples=%d dlib_ms=%.0f status=%s",
            sessions.gaze_session_tag(session_id), prompt_index, attempt_number_used,
            len(frames), sum(1 for box in face_boxes if box is not None),
            sum(1 for box, ok in zip(face_boxes, frontal) if box is not None and ok),
            qualifying, rejected,
            len(excused_loss), ignored_second_faces, _log_ratio(max_second_ratio),
            len(positions), face_jumps,
            IDENTITY_MAX_SAMPLES_PER_STEP, dlib_ms,
            failure or ("insufficient_frames" if skipped_identity else "encoded"),
        )
        if failure is not None:
            raise FaceEncodingError(failure)

        if identity_groups is not None and not skipped_identity:
            before_positions, after_positions = identity_groups
            before_encodings = [
                encoding for position, encoding, _error in encoded
                if position in before_positions
            ]
            after_encodings = [
                encoding for position, encoding, _error in encoded
                if position in after_positions
            ]
            if not before_encodings or not after_encodings:
                raise FaceEncodingError("occlusion_face_identity_unavailable")
            occlusion_distance = sessions._median([
                sessions.l2_distance(before, after)
                for before in before_encodings for after in after_encodings
            ])
            if occlusion_distance >= sessions.IDENTITY_MAX_DISTANCE:
                sessions.record_step_face_match(
                    session, prompt_index, attempt_number_used, False,
                    occlusion_distance, "occlusion_before_after",
                )
                sessions.record_prompt_result(
                    session, prompt, False, reaction_ms, prompt_index,
                    attempt_number=attempt_number_used,
                )
                return _finalize_response(
                    False, "Face match failed after occlusion", session,
                    prompt_index, phone, extra={"face_match": False},
                )

        with _enrollment_stage(
            "verify_prompt.mean_face_encoding",
            encoding_count=len(encodings),
        ):
            mean_enc = _mean_encoding(encodings) if encodings else None
    except FaceEncodingError as exc:
        sessions.record_prompt_result(
            session, prompt, False, reaction_ms, prompt_index,
            attempt_number=attempt_number_used,
        )
        return _finalize_response(
            False, f"Face encoding failed: {exc}", session, prompt_index, phone
        )

    if skipped_identity:
        return _finish_step_without_identity(
            session, session_id, prompt, prompt_index, attempt_number_used,
            phone, liveness_ok, liveness_detail, reaction_ms, qualifying, rejected,
        )

    if mean_enc is None:
        sessions.record_prompt_result(
            session, prompt, False, reaction_ms, prompt_index,
            attempt_number=attempt_number_used,
        )
        return _finalize_response(
            False, "Face encoding failed: no valid embeddings",
            session, prompt_index, phone,
        )

    _keep_appearance_samples(
        session, prompt_index, decoded_frames, landmark_frames, frame_times, positions,
    )

    with _enrollment_stage("verify_prompt.user_lookup"):
        user = users_collection.find_one({"phone": phone}) if phone else None

    sampled = [(position, encoding) for position, encoding, _error in encoded if encoding is not None]
    references = sessions.identity_references(session, exclude_index=prompt_index)
    brackets = [*cv_engine.face_box_jumps(face_boxes), *face_loss_breaks]

    if user and user.get("face_encoding"):
        try:
            stored = validate_face_encoding(user["face_encoding"])
        except FaceEncodingError as exc:
            sessions.record_prompt_result(
                session, prompt, False, reaction_ms, prompt_index,
                attempt_number=attempt_number_used,
            )
            return _finalize_response(
                False, f"Stored face encoding is invalid: {exc}",
                session, prompt_index, phone,
            )
        # The stored template and this session's references each judge the
        # step by the median distance of its samples.
        step_distance, per_sample, parts, inliers = _step_identity_distances(
            sampled, stored, references, brackets,
        )
        face_match = bool(
            step_distance is not None and step_distance < sessions.IDENTITY_MAX_DISTANCE
        )
        sessions.record_step_face_match(
            session, prompt_index, attempt_number_used, face_match, step_distance,
            "stored_template",
            detail=_identity_log_detail(per_sample, quality, parts, qualifying, rejected),
        )
        final_ok = bool(
            face_match and liveness_ok and not session["identity_inconsistent"]
        )
        attempt["verification"]["face_match_passed"] = face_match

        if final_ok:
            # The mean of the samples that matched: an odd one never
            # pollutes the staged face (and so the template).
            sessions.stage_candidate_encoding(session, prompt_index, _mean_encoding(inliers))

        sessions.record_prompt_result(
            session, prompt, final_ok, reaction_ms, prompt_index,
            attempt_number=attempt_number_used,
        )
        if final_ok:
            with _enrollment_stage("verify_prompt.enrollment_commit"):
                _commit_enrollment_face_encoding(session, phone, prompt_index)

        detail = (
            "Liveness and face match passed" if final_ok
            else "Face match failed" if not face_match
            else liveness_detail if not liveness_ok
            else "Enrollment identity continuity failed"
        )
        return _finalize_response(final_ok, detail, session, prompt_index, phone, extra={
            "distance": float(parts["template"]) if parts["template"] is not None else None,
            "face_match": face_match,
            "liveness_ok": liveness_ok,
        })

    else:
        # Against the heartbeat samples and the other steps (median per
        # sample), or, with none yet, between this step's own samples.
        step_distance, per_sample, parts, inliers = _step_identity_distances(
            sampled, None, references, brackets,
        )
        identity_consistent = (
            step_distance is None or step_distance < sessions.IDENTITY_MAX_DISTANCE
        )
        sessions.record_step_face_match(
            session, prompt_index, attempt_number_used, identity_consistent,
            step_distance, "session_references",
            detail=_identity_log_detail(per_sample, quality, parts, qualifying, rejected),
        )
        if identity_consistent and liveness_ok:
            sessions.stage_candidate_encoding(session, prompt_index, _mean_encoding(inliers))
        identity_consistent = identity_consistent and not session["identity_inconsistent"]
        attempt["verification"]["identity_consistency_passed"] = (
            identity_consistent
        )
        prompt_ok = bool(liveness_ok and identity_consistent)
        sessions.record_prompt_result(
            session, prompt, prompt_ok, reaction_ms, prompt_index,
            attempt_number=attempt_number_used,
        )
        committed = False
        if prompt_ok:
            with _enrollment_stage("verify_prompt.enrollment_commit"):
                committed = _commit_enrollment_face_encoding(
                    session, phone, prompt_index
                )

        if committed and sessions.all_prompt_results_passed(session):
            detail = "Enrollment complete"
        elif committed:
            detail = "Development-only partial face enrollment saved"
        elif prompt_ok:
            detail = "Enrollment prompt passed"
        elif not liveness_ok:
            detail = liveness_detail
        else:
            detail = "Face match failed"
        return _finalize_response(prompt_ok, detail, session, prompt_index, phone, extra={
            "face_match": identity_consistent,
            "liveness_ok": liveness_ok,
        })


IDENTITY_INSUFFICIENT_FRAMES_DETAIL = (
    "Not enough clear frames to check your face: face the camera and hold still"
)


def _finish_step_without_identity(session, session_id, prompt, prompt_index,
                                  attempt_number, phone, liveness_ok, liveness_detail,
                                  reaction_ms, qualifying, rejected):
    """A step whose frames were too poor for a face check
    (identity=insufficient_frames): no mismatch is counted and no encoding
    is staged. It passes on liveness alone only while enough other steps can
    still provide the ENROLLMENT_MIN_FACE_EVIDENCE_STEPS needed to save the
    enrollment; otherwise it fails (retryable) so the user redoes it."""
    prompts = session.get("prompts") or []
    results = session.get("prompt_results_by_index") or []
    evidence = sessions.face_evidence_steps(session, exclude_index=prompt_index)
    pending = [
        position for position in range(len(prompts))
        if position != prompt_index
        and not (
            position < len(results) and isinstance(results[position], dict)
            and results[position].get("ok") is True
        )
    ]
    needed = min(sessions.ENROLLMENT_MIN_FACE_EVIDENCE_STEPS, len(prompts))
    can_skip = len(evidence) + len(pending) >= needed
    sessions.record_step_face_match(
        session, prompt_index, attempt_number, None, None, "skipped",
        detail=(
            f"identity=insufficient_frames qualifying_frames={qualifying} "
            f"min_frames={ENROLL_IDENTITY_MIN_FRAMES} rejected={rejected} "
            f"face_evidence_steps={len(evidence)} step_passes_without_face="
            f"{bool(can_skip and liveness_ok)}"
        ),
    )
    step_ok = bool(can_skip and liveness_ok and not session["identity_inconsistent"])
    sessions.record_prompt_result(
        session, prompt, step_ok, reaction_ms, prompt_index,
        attempt_number=attempt_number,
    )
    committed = False
    if step_ok:
        with _enrollment_stage("verify_prompt.enrollment_commit"):
            committed = _commit_enrollment_face_encoding(session, phone, prompt_index)
    if committed and sessions.all_prompt_results_passed(session):
        detail = "Enrollment complete"
    elif step_ok:
        detail = "Enrollment prompt passed"
    elif not liveness_ok:
        detail = liveness_detail
    elif not can_skip:
        detail = IDENTITY_INSUFFICIENT_FRAMES_DETAIL
    else:
        detail = "Enrollment identity continuity failed"
    return _finalize_response(step_ok, detail, session, prompt_index, phone, extra={
        "face_match": None,
        "identity": "insufficient_frames",
        "liveness_ok": liveness_ok,
    })


def _do_verify_prompt(
    phone, session_id, prompt_index, frames, timestamps,
    monitor_frames, monitor_timestamps, reveal_shown_at,
    monotonic_timestamps=None, frame_ids=None, frame_indices=None,
    attempt_number=None, reveal_received_monotonic_ms=None, received_ms=None,
):
    """One action-prompt attempt, gated server-side before any CV runs:
    it must answer this step's latest reveal (one verify per reveal), arrive
    within the response window + network grace of the server's reveal time,
    and carry frames captured inside that window. Any failure counts as an
    attempt but leaves the step retryable unless face identity fails."""
    received_ms = time.time() * 1000 if received_ms is None else received_ms
    session = sessions.get_session(session_id) if session_id else None
    if (
        session is None
        or type(prompt_index) is not int
        or not 0 <= prompt_index < len(session.get("prompts", []))
    ):
        return _verify_prompt_with_evidence(
            phone, session_id, prompt_index, frames, timestamps,
            monitor_frames, monitor_timestamps, reveal_shown_at,
            monotonic_timestamps, frame_ids, frame_indices, attempt_number,
        )
    sessions.assert_owner(session, phone)
    if session.get("profile_committed"):
        return {"ok": False, "detail": "enrollment_already_completed"}

    timing, refusal = sessions.begin_action_verify(
        session, prompt_index, attempt_number, received_ms,
    )
    if refusal is not None:
        _log_action_attempt(session_id, session, prompt_index, None, False,
                            refusal, len(frames))
        return {"ok": False, "detail": refusal,
                **_action_attempt_fields(session, prompt_index)}

    result = None
    try:
        timing_error = _action_timing_error(
            timing, len(frames), monotonic_timestamps,
            reveal_received_monotonic_ms,
        )
        if timing_error is not None:
            sessions.record_prompt_result(
                session, session["prompts"][prompt_index], False, None,
                prompt_index, attempt_number=timing["attempt"],
            )
            result = {"ok": False, "detail": timing_error}
        else:
            result = _verify_prompt_with_evidence(
                phone, session_id, prompt_index, frames, timestamps,
                monitor_frames, monitor_timestamps, reveal_shown_at,
                monotonic_timestamps, frame_ids, frame_indices,
                timing["attempt"],
            )
        lost = sessions.step_continuity_failure(session, prompt_index)
        if lost is not None:
            result = _continuity_lost_result(
                session, prompt_index, timing["attempt"], lost, result,
            )
        result.update(_action_attempt_fields(session, prompt_index))
        _log_action_attempt(
            session_id, session, prompt_index, timing["attempt"],
            bool(result.get("ok")), result.get("detail"), len(frames),
            timing["elapsed_ms"],
        )
        return result
    finally:
        sessions.finish_action_attempt(
            session, prompt_index, bool(result and result.get("ok")),
        )


def _continuity_lost_result(session, prompt_index, attempt_number, reason, result):
    """The step attempt lost continuity (a no-face streak or heartbeat gap
    while it was in progress): it fails whatever its frames showed, and is
    retried with a new action. Completed steps are kept."""
    with session["behavioral_lock"]:
        session["candidate_encodings"][prompt_index] = None
        sessions.record_prompt_result(
            session, session["prompts"][prompt_index], False, None,
            prompt_index, attempt_number=attempt_number,
        )
    sessions.ENROLL_LOGGER.info(
        "ENROLL_STEP_CONTINUITY session=%s index=%d attempt=%s reason=%s "
        "frames_result=%s result=FAIL retry=new_action",
        sessions.gaze_session_tag(session.get("session_id")), prompt_index,
        attempt_number, str(reason).replace(" ", "_"),
        "PASS" if result.get("ok") else "FAIL",
    )
    failed = {
        "ok": False,
        "detail": sessions.CONTINUITY_STEP_DETAIL,
        "continuity_reason": reason,
        "liveness_ok": result.get("liveness_ok", False),
        "face_match": result.get("face_match", False),
    }
    if "session" in result:
        failed["session"] = result["session"]
    return failed


def _verify_prompt_with_evidence(
    phone, session_id, prompt_index, frames, timestamps,
    monitor_frames, monitor_timestamps, reveal_shown_at,
    monotonic_timestamps=None, frame_ids=None, frame_indices=None,
    attempt_number=None,
):
    session = sessions.get_session(session_id) if session_id else None
    result = _process_verify_prompt(
        phone, session_id, prompt_index, frames, timestamps,
        monitor_frames, monitor_timestamps, reveal_shown_at,
        monotonic_timestamps, frame_ids, frame_indices, attempt_number,
    )
    if (
        session is None
        or type(prompt_index) is not int
        or not 0 <= prompt_index < len(session.get("prompts", []))
        or result.get("detail") in {"duplicate_attempt", "attempt_in_progress"}
    ):
        return result

    try:
        participant_id = session.get("participant_id")
        if not participant_id:
            participant_id = _authenticated_member_id(phone)
            session["participant_id"] = participant_id

        attempts = session.get("behavioral_attempts", {})
        if type(attempt_number) is int and attempt_number >= 1:
            attempt = attempts.get((prompt_index, attempt_number))
        else:
            matching_attempts = [
                attempt for (index, _number), attempt in attempts.items()
                if index == prompt_index
            ]
            attempt = max(
                matching_attempts,
                key=lambda item: item["attempt_number"],
                default=None,
            )
        if attempt is None:
            return result
        evidence_attempt_number = attempt["attempt_number"]
        verification = attempt.get("verification", {})
        valid_frames = attempt.get("valid_frames", 0)
        invalid_frames = attempt.get("invalid_frames", 0)
        gaze_session = sessions.SESSIONS.get(session.get("gaze_session_id"))
        gaze_passed = None
        if gaze_session is not None:
            gaze_results = gaze_session.get("gaze_results", [])
            gaze_passed = (
                all(value is True for value in gaze_results)
                if gaze_results else False
            )
        flags = sessions.session_flags(session)
        prompt_passed = verification.get("prompt_liveness_passed")
        face_match_passed = verification.get("face_match_passed")
        identity_passed = verification.get("identity_consistency_passed")
        attempted = []
        passed_checks = []
        if session.get("enrollment_consent"):
            attempted.append("consent")
            passed_checks.append("consent")
        elif result.get("detail") == "enrollment_consent_required":
            attempted.append("consent")
        if gaze_session is not None:
            attempted.append("gaze")
            if gaze_passed:
                passed_checks.append("gaze")
        if attempt:
            attempted.append("frame_quality")
            if valid_frames > 0:
                passed_checks.append("frame_quality")
        if prompt_passed is not None:
            attempted.append("liveness")
            if prompt_passed:
                passed_checks.append("liveness")
        if face_match_passed is not None:
            attempted.append("face_match")
            if face_match_passed:
                passed_checks.append("face_match")
        if identity_passed is not None:
            attempted.append("identity_consistency")
            if identity_passed:
                passed_checks.append("identity_consistency")
        if monitor_frames:
            attempted.append("session_continuity")
            if flags["continuity_ok"]:
                passed_checks.append("session_continuity")

        liveness_results = {
            "gaze_passed": gaze_passed,
            "prompt_passed": prompt_passed,
            "face_match_passed": face_match_passed,
            "identity_consistency_passed": identity_passed,
            "continuity_passed": flags["continuity_ok"],
        }
        distance = result.get("distance")
        failure_reasons = (
            [] if result.get("ok") else [failure_code(result.get("detail"))]
        )
        with _enrollment_stage("verify_prompt.provisional_evidence_write"):
            record_provisional_evidence(
                provisional_evidence_collection,
                participant_id=participant_id,
                session_id=session_id,
                prompt_index=prompt_index,
                prompt_code=session["prompts"][prompt_index],
                attempt_number=evidence_attempt_number,
                ttl_seconds=PROVISIONAL_EVIDENCE_TTL_SECONDS,
                checks_attempted=attempted,
                checks_passed=passed_checks,
                valid_frame_count=valid_frames,
                invalid_frame_count=invalid_frames,
                match_distance=distance,
                liveness_results=liveness_results,
                failure_reasons=failure_reasons,
            )
        if session.get("profile_committed"):
            successful_attempts = [
                {"prompt_index": index, "attempt_number": prompt_result["attempt_number"]}
                for index, prompt_result in enumerate(
                    session.get("prompt_results_by_index", [])
                )
                if prompt_result and prompt_result.get("ok")
            ]
            with _enrollment_stage("verify_prompt.provisional_evidence_verify"):
                mark_session_verified(
                    provisional_evidence_collection,
                    participant_id,
                    session_id,
                    successful_attempts,
                )
    except PyMongoError as exc:
        logger.exception(
            "Could not persist provisional enrollment evidence "
            "(%s).",
            type(exc).__name__,
        )
    except HTTPException as exc:
        logger.exception(
            "Could not resolve a trusted participant for provisional evidence "
            "(status=%s).",
            exc.status_code,
        )

    return result


def _mean_encoding(encodings):
    if encodings is None:
        return None

    try:
        encodings = list(encodings)
    except TypeError as exc:
        raise FaceEncodingError("invalid_face_encodings") from exc

    if not encodings:
        return None

    validated = [validate_face_encoding(encoding) for encoding in encodings]
    mean = np.mean(np.asarray(validated, dtype=np.float64), axis=0)
    return validate_face_encoding(mean)


def _commit_development_partial_face_encoding(session, phone, prompt_index, consent):
    if not _development_partial_enrollment_enabled():
        return False

    prompts = session.get("prompts")
    results = session.get("prompt_results_by_index")
    if (
        not isinstance(prompts, list)
        or not isinstance(results, list)
        or len(prompts) != DEFAULT_PROMPT_COUNT
        or prompt_index is None
        or not 0 <= prompt_index < len(results)
        or not isinstance(results[prompt_index], dict)
        or results[prompt_index].get("ok") is not True
    ):
        return False

    successful_indexes = [
        index
        for index, result in enumerate(results)
        if isinstance(result, dict) and result.get("ok") is True
    ]
    if not 1 <= len(successful_indexes) < DEFAULT_PROMPT_COUNT:
        return False

    flags = sessions.session_flags(session)
    if not flags["continuity_ok"] or not flags["identity_consistent"]:
        return False

    candidates = session.get("candidate_encodings")
    if not isinstance(candidates, list) or len(candidates) != len(prompts):
        return False
    evidence = [candidates[index] for index in successful_indexes
                if candidates[index] is not None]
    if len(evidence) < sessions.ENROLLMENT_MIN_FACE_EVIDENCE_STEPS:
        return False          # too few steps whose face was checked
    try:
        face_encoding = _mean_encoding(evidence)
    except FaceEncodingError:
        logger.exception("Development partial enrollment has invalid face encodings.")
        return False
    if face_encoding is None:
        return False

    try:
        with _enrollment_stage("enrollment_commit.partial_user_lookup"):
            user = users_collection.find_one({"phone": phone})
    except PyMongoError as exc:
        logger.exception(
            "Development partial enrollment could not load the user (%s).",
            type(exc).__name__,
        )
        return False
    if user is None:
        return False

    if _identity_verification_summary(user)["status"] == "verified":
        return False

    previous_identity = user.get("identity_verification")
    previous_encoding = user.get("face_encoding")
    try:
        validate_face_encoding(previous_encoding)
        store_face_encoding = False
    except FaceEncodingError:
        if previous_encoding is not None and not (
            isinstance(previous_encoding, list) and not previous_encoding
        ):
            return False
        store_face_encoding = True

    identity_verification = {
        "status": "incomplete",
        "checks_passed": len(successful_indexes),
        "checks_required": DEFAULT_PROMPT_COUNT,
        "verified_at": None,
        "development_only": True,
    }
    update_filter = {"phone": phone}
    for field in ("face_encoding", "identity_verification"):
        if field in user:
            update_filter[field] = user[field]
        else:
            update_filter[field] = {"$exists": False}
    update_fields = {
        "identity_verification": identity_verification,
        "enrollment_consent": {
            "version": consent["version"],
            "consented_at": consent["consented_at"],
        },
    }
    if store_face_encoding:
        update_fields["face_encoding"] = face_encoding
        update_fields["face_encoding_provenance"] = _new_template_provenance()

    try:
        with _enrollment_stage("enrollment_commit.partial_user_update"):
            result = users_collection.update_one(
                update_filter,
                {"$set": update_fields},
            )
    except PyMongoError as exc:
        logger.exception(
            "Development partial enrollment could not update the user (%s).",
            type(exc).__name__,
        )
        return False

    if getattr(result, "matched_count", 0) != 1:
        logger.error(
            "Development partial enrollment detected a concurrent or missing "
            "user update; no partial enrollment data was committed."
        )
        return False
    return True


# Appearance baseline checks (appearance/, docs/CONTRACTS.md): at most this
# many of a step's identity frames are kept in the session for extraction at
# the final commit. Nothing is kept while no baseline check is registered.
APPEARANCE_ENROLLMENT_FRAMES_PER_STEP = 3


def _keep_appearance_samples(session, prompt_index, decoded_frames, landmark_frames,
                             frame_times, positions):
    """Keep a step's identity frames (frontal, single face) for the
    appearance baseline checks; a retried step replaces its own."""
    if not appearance.baseline_checks():
        return
    kept = [
        {
            "image_bgr": decoded_frames[p],
            "landmarks": landmark_frames[p] if p < len(landmark_frames) else None,
            "timestamp": float(frame_times[p]) / 1000.0 if p < len(frame_times) else 0.0,
        }
        for p in list(positions)[:APPEARANCE_ENROLLMENT_FRAMES_PER_STEP]
        if p < len(decoded_frames)
    ]
    with session["behavioral_lock"]:
        session.setdefault("appearance_samples", {})[prompt_index] = kept


def _enrollment_appearance_features(session, now):
    """{name: entry} for users.appearance_features, {} when there is nothing
    to store (then the field is left as it is)."""
    samples = session.get("appearance_samples") or {}
    frames = [frame for index in sorted(samples) for frame in samples[index]]
    return appearance.build_appearance_features(frames, captured_at=now)


def _commit_enrollment_face_encoding(session, phone, prompt_index):
    """Persist eligible face identity; build behavior profile only after full checks."""
    if sessions.step_continuity_failure(session, prompt_index) is not None:
        # This step's attempt lost continuity: it can never count as passed.
        return False
    if session.get("commit_blocked") or session.get("dead_reason"):
        # A skipped step (development) or a dead session never commits,
        # not even a development partial enrollment.
        return False
    with session["behavioral_lock"]:
        consent = session.get("enrollment_consent")
        if (
            not isinstance(consent, dict)
            or consent.get("version") != ENROLLMENT_CONSENT_VERSION
            or not isinstance(consent.get("consented_at"), datetime)
        ):
            return False
        if (
            not sessions.is_last_prompt(session, prompt_index)
            or not sessions.all_prompt_results_passed(session)
        ):
            return _commit_development_partial_face_encoding(
                session, phone, prompt_index, consent
            )

        flags = sessions.session_flags(session)
        if not flags["continuity_ok"] or not flags["identity_consistent"]:
            return False

        encodings = sessions.get_candidate_encodings(session)
        if encodings is None:
            return False

        face_encoding = _mean_encoding(encodings)
        if face_encoding is None:
            return False

        try:
            with _enrollment_stage("enrollment_commit.user_lookup"):
                user = users_collection.find_one({"phone": phone})
        except PyMongoError as exc:
            logger.exception(
                "Enrollment persistence failed while loading the user (%s).",
                type(exc).__name__,
            )
            return False

        session_id = session["session_id"]
        now = datetime.now(timezone.utc)
        previous_profile = user.get("behavioral_profile") if user else None
        existing_sessions = (
            previous_profile.get("enrollment_sessions", [])
            if isinstance(previous_profile, dict) else []
        )
        existing_profile_is_valid = (
            isinstance(previous_profile, dict)
            and previous_profile.get("version") == BEHAVIORAL_PROFILE_VERSION
            and isinstance(existing_sessions, list)
            and previous_profile.get("sessions_count") == len(existing_sessions)
            and all(
                isinstance(item, dict)
                and isinstance(item.get("features"), dict)
                and isinstance(item.get("quality"), dict)
                and isinstance(item.get("total_observations"), int)
                for item in existing_sessions
            )
        )
        if user and existing_profile_is_valid and any(
            item.get("session_id") == session_id
            for item in existing_sessions
        ):
            try:
                stored_encoding = validate_face_encoding(
                    user.get("face_encoding")
                )
            except FaceEncodingError:
                return False
            if not np.array_equal(
                np.asarray(stored_encoding),
                np.asarray(face_encoding),
            ):
                logger.error(
                    "Enrollment commit found conflicting data for a stored session."
                )
                return False
            session["profile_committed"] = True
            return True

        try:
            with _enrollment_stage("enrollment_commit.behavioral_profile_build"):
                behavioral_profile = build_behavioral_profile(
                    session,
                    session_id,
                    previous_profile=previous_profile,
                    created_at=now,
                )
        except ValueError as exc:
            logger.exception(
                "Behavioral profile could not be prepared (%s).", str(exc)
            )
            return False

        successful_prompt_count = sum(
            result is not None and result.get("ok") is True
            for result in session.get("prompt_results_by_index", [])
        )
        identity_status = (
            "verified"
            if len(session.get("prompts", [])) == DEFAULT_PROMPT_COUNT
            and successful_prompt_count == DEFAULT_PROMPT_COUNT
            else "incomplete"
        )
        identity_verification = {
            "status": identity_status,
            "checks_passed": successful_prompt_count,
            "checks_required": DEFAULT_PROMPT_COUNT,
            "verified_at": now if identity_status == "verified" else None,
        }

        appearance_features = _enrollment_appearance_features(session, now)
        appearance_fields = (
            {"appearance_features": appearance_features} if appearance_features else {}
        )
        if user is None:
            try:
                with _enrollment_stage("enrollment_commit.user_insert"):
                    users_collection.insert_one({
                        "phone": phone,
                        "name": None,
                        "member_id": session.get("participant_id") or _new_member_id(),
                        "face_encoding": face_encoding,
                        "face_encoding_provenance": _new_template_provenance(now),
                        "behavioral_profile": behavioral_profile,
                        "identity_verification": identity_verification,
                        "enrollment_consent": {
                            "version": consent["version"],
                            "consented_at": consent["consented_at"],
                        },
                        **appearance_fields,
                    })
            except PyMongoError as exc:
                logger.exception(
                    "Enrollment persistence failed while creating the user (%s).",
                    type(exc).__name__,
                )
                return False
        else:
            try:
                update_filter = {"phone": phone}
                if "behavioral_profile" in user:
                    update_filter["behavioral_profile"] = previous_profile
                else:
                    update_filter["behavioral_profile"] = {"$exists": False}
                with _enrollment_stage("enrollment_commit.user_update"):
                    result = users_collection.update_one(
                        update_filter,
                        {"$set": {
                            "face_encoding": face_encoding,
                            "face_encoding_provenance": _new_template_provenance(now),
                            "behavioral_profile": behavioral_profile,
                            "identity_verification": identity_verification,
                            "enrollment_consent": {
                                "version": consent["version"],
                                "consented_at": consent["consented_at"],
                            },
                            **appearance_fields,
                        }},
                    )
            except PyMongoError as exc:
                logger.exception(
                    "Enrollment persistence failed while updating the user (%s).",
                    type(exc).__name__,
                )
                return False
            if getattr(result, "matched_count", 0) != 1:
                logger.error(
                    "Enrollment persistence detected a concurrent or missing "
                    "profile update; no enrollment data was committed."
                )
                return False

        session["profile_committed"] = True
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
            print(f"SESSION FINALIZED: continuity_ok={flags['continuity_ok']}, "
                  f"identity_consistent={flags['identity_consistent']}")

            if not sessions.all_prompt_results_passed(session):
                resp["ok"] = False
                resp["detail"] = "enrollment_session_failed"
            elif not flags["continuity_ok"] or not flags["identity_consistent"]:
                resp["ok"] = False
                resp["detail"] = "session_integrity_failed"
            elif not session.get("profile_committed"):
                resp["ok"] = False
                resp["detail"] = "enrollment_profile_not_committed"

    return resp


def _do_join_verify(phone, frames, gaze_session_id=None):
    """Verify fresh caller frames against their enrolled face baseline, then
    issue a short-lived call_token for /call/monitor and /call/signal.

    Gated FIRST on a 3-dot gaze-following check: gaze_session_id must name
    a gaze session (created via /enroll/gaze-challenge?dot_count=3, then
    fully revealed + verified via /enroll/gaze-reveal + /enroll/gaze-verify)
    that has already passed every dot. Join fails outright if that's
    missing/expired/incomplete/failed; face identity is then checked using
    server-generated encodings from the submitted frames.

    The gaze steps are bound to the same face too, in every mode including
    LIVENESS_TEST_MODE (see _join_identity_chain_failure): two steps by the
    enrolled user and one by someone else no longer pass just because the
    join frames taken at the end match.
    """
    # Each step's dlib check ran in the background while the next dot was
    # shown; every one must be final before the session can be claimed.
    pending_session = sessions.SESSIONS.get(gaze_session_id) if gaze_session_id else None
    if pending_session is not None:
        sessions.assert_owner(pending_session, phone)
        if not _await_gaze_identity(pending_session):
            _log_join_verify(gaze_session_id, False, "gaze_identity_unverified")
            return {"ok": False, "detail": "gaze_identity_unverified"}

    gaze_session = sessions.claim_gaze_session_for_join(gaze_session_id, phone)
    if gaze_session is None:
        dead_reason = sessions.gaze_session_dead_reason(pending_session)
        detail = (
            dead_reason if dead_reason in JOIN_REPORTED_DEAD_REASONS
            else "gaze_check_failed"
        )
        _log_join_verify(gaze_session_id, False, detail)
        return {"ok": False, "detail": detail}

    # A user who verified an OTP but never enrolled has a record with no
    # face_encoding — that is "not enrolled" just as much as no record.
    user = users_collection.find_one({"phone": phone})
    if user is None or not user.get("face_encoding"):
        raise HTTPException(status_code=404, detail="not_enrolled")
    identity_summary = _identity_verification_summary(user)
    face_counts = []
    frame_sizes = []
    template = _template_provenance(user)

    def fail(detail, distance=None, max_enrolled=None):
        # Every refusal is logged (JOIN_VERIFY), with the per-frame face
        # counts, so a join the UI rejects can always be traced.
        _log_join_verify(gaze_session_id, False, detail, distance, max_enrolled,
                         template, face_counts=face_counts, frame_sizes=frame_sizes)
        return {"ok": False, "detail": detail}

    if not identity_summary["call_eligible"]:
        return fail("identity_verification_incomplete")

    if not frames:
        return fail("no_frames")
    if len(frames) > JOIN_VERIFY_MAX_FRAMES:
        return fail("too_many_frames")

    decoded_frames = []
    for dataurl in frames:
        frame = _decode_frame(dataurl)
        if frame is None:
            return fail("invalid_frame")
        decoded_frames.append(frame)
        frame_sizes.append((frame.shape[1], frame.shape[0]))

    try:
        enrolled_encoding = validate_face_encoding(user["face_encoding"])
    except FaceEncodingError:
        return fail("invalid_enrollment")

    # MediaPipe on every join frame, under the same face rules as a gaze
    # step (_gaze_step_face_check): a second face in ANY frame fails, and at
    # least GAZE_MIN_SINGLE_FACE_FRACTION of the frames must show exactly
    # one face. A single face-less frame (a blink, motion blur, a turn of the
    # head while the last answer was sent) no longer fails a join whose gaze
    # steps all passed; it is simply not used. dlib then encodes
    # JOIN_IDENTITY_SAMPLE_FRAMES evenly spaced single-face frontal frames
    # (plus both sides of any face-box jump) at their MediaPipe boxes, and
    # EVERY encoded frame must match the enrolled face (unchanged).
    face_boxes = []
    frontal = []
    for frame in decoded_frames:
        landmarks, face_count = cv_engine.extract_landmarks_with_face_count(frame)
        face_counts.append(face_count)
        box = (
            cv_engine.face_box(landmarks, frame.shape[1], frame.shape[0])
            if face_count == 1 else None
        )
        face_boxes.append(box)
        frontal.append(box is not None and cv_engine.is_identity_frontal(landmarks))
    if any(count >= 2 for count in face_counts):
        return fail("multiple_faces_detected")
    single = sum(box is not None for box in face_boxes)
    if not single or single < GAZE_MIN_SINGLE_FACE_FRACTION * len(face_boxes):
        return fail("no_face_detected")

    positions, _jumps = _face_sample_positions(
        face_boxes, JOIN_IDENTITY_SAMPLE_FRAMES, frontal=frontal,
    )
    if not positions:
        return fail("no_frontal_face")
    join_encodings = []
    for position in positions:
        try:
            encoding = ml_signals.compute_encoding_at(
                decoded_frames[position], face_boxes[position],
            )
            join_encodings.append(validate_face_encoding(encoding))
        except FaceEncodingError as exc:
            return fail(str(exc))

    try:
        mean_encoding = _mean_encoding(join_encodings)
    except FaceEncodingError:
        return fail("invalid_face_encoding")
    if mean_encoding is None:
        return fail("no_usable_face_encoding")

    distance = sessions.l2_distance(enrolled_encoding, mean_encoding)
    # The worst enrolled-face distance over the join frames and the gaze
    # steps' encodings: what a face_mismatch here was decided on.
    compared = list(join_encodings) + [
        encoding for encoding in (gaze_session.get("gaze_step_encodings") or [])
        if encoding is not None
    ]
    max_enrolled = max(
        (sessions.l2_distance(enrolled_encoding, value) for value in compared),
        default=None,
    )
    if not math.isfinite(distance) or distance >= JOIN_FACE_MATCH_THRESHOLD:
        return fail("face_mismatch", distance, max_enrolled)

    chain_failure = _join_identity_chain_failure(
        gaze_session, enrolled_encoding, join_encodings, mean_encoding,
    )
    if chain_failure is not None:
        return fail(chain_failure, distance, max_enrolled)
    _log_join_verify(gaze_session_id, True, "ok", distance, max_enrolled, template,
                     face_counts=face_counts, frame_sizes=frame_sizes)

    _evict_expired_call_tokens()
    call_token = uuid4().hex
    tracker = EscalationTracker()
    CALL_TOKENS[call_token] = {
        "phone": phone,
        "member_id": ensure_member_id(user, phone),
        "name": user.get("name"),
        "identity_verification_status": identity_summary["status"],
        "gaze_verification_status": "passed",
        "room_id": None,
        "created": time.time(),
        # Detector state remains unknown until a validated detector exists.
        "tracker": tracker,
        "next_challenge_at": None,
        "last_liveness_challenge_status": "passed",
        "challenge_opportunities": 0,
        "challenge_prompt": None,
        "challenge_started_at": None,
        "revoked": False,
        # Server-only inputs to the Trust Dashboard (face match + liveness).
        "trust_evidence": _new_trust_evidence(distance, gaze_passed=True),
    }
    return {"ok": True, "call_token": call_token}


def _new_trust_evidence(face_distance=None, gaze_passed=False):
    """Server-side evidence behind the face_match and liveness signals
    (verification_fusion.evidence_inputs). The raw distance never leaves the
    server; only verification_fusion.public_dashboard() scores do.

    liveness_outcomes: 1.0 per pass (the join gaze check, in-call
    challenges), 0.0 per failed or timed-out challenge, oldest first.
    """
    distance = None if face_distance is None else float(face_distance)
    return {
        "face_distance": distance,
        "face_threshold": JOIN_FACE_MATCH_THRESHOLD,
        "face_source": "join",
        "join_face_mismatch": (
            distance is not None
            and not (math.isfinite(distance) and distance < JOIN_FACE_MATCH_THRESHOLD)
        ),
        "liveness_outcomes": [1.0] if gaze_passed else [],
        # Wall time of the last liveness pass (GenConViT liveness blend).
        "liveness_passed_at": time.time() if gaze_passed else None,
    }


def _trust_evidence(call_session):
    """This call session's trust evidence, created on first use (sessions
    built directly, e.g. in tests, have no join distance)."""
    evidence = call_session.get("trust_evidence")
    if not isinstance(evidence, dict):
        evidence = _new_trust_evidence(
            gaze_passed=call_session.get("gaze_verification_status") == "passed"
        )
        call_session["trust_evidence"] = evidence
    return evidence


def _record_liveness_outcome(call_session, passed):
    evidence = _trust_evidence(call_session)
    # A judged outcome replaces an earlier inconclusive one.
    evidence["liveness_inconclusive"] = False
    outcomes = evidence.setdefault("liveness_outcomes", [])
    outcomes.append(1.0 if passed else 0.0)
    del outcomes[:-32]
    if passed:
        evidence["liveness_passed_at"] = time.time()


async def _refresh_trust_dashboard(call_session):
    """Publish this member's monitoring summary now, so the room sees a new
    liveness outcome without waiting for the next analysed frame."""
    room_id = call_session.get("room_id")
    if not room_id:
        return
    try:
        await livekit_monitoring.livekit_monitoring.refresh_participant(
            room_id, _member_id(call_session)
        )
    except Exception:
        logger.exception("Trust dashboard refresh failed room=%s.", room_id)


def _join_identity_chain_failure(gaze_session, enrolled, join_encodings, join_mean):
    """Tie the claimed gaze session's steps and the join frames to one face.

    Re-checks at join time what gaze-verify recorded: every step carries a
    face encoding, each is within JOIN_FACE_MATCH_THRESHOLD of the enrolled
    encoding and of every other step, every join frame matches the enrolled
    encoding on its own, and the join frames' mean matches every step.
    Returns a failure detail, or None.
    """
    threshold = JOIN_FACE_MATCH_THRESHOLD

    def far(a, b):
        distance = sessions.l2_distance(a, b)
        return not math.isfinite(distance) or distance >= threshold

    step_encodings = gaze_session.get("gaze_step_encodings")
    if (
        not isinstance(step_encodings, list)
        or len(step_encodings) != gaze_session.get("dot_count")
        or any(encoding is None for encoding in step_encodings)
    ):
        return "gaze_identity_unverified"
    try:
        steps = [validate_face_encoding(encoding) for encoding in step_encodings]
    except FaceEncodingError:
        return "gaze_identity_unverified"

    if any(far(enrolled, step) for step in steps):
        return "face_mismatch"
    for position, step in enumerate(steps):
        if any(far(step, other) for other in steps[position + 1:]):
            return "gaze_steps_different_faces"
    if any(far(enrolled, encoding) for encoding in join_encodings):
        return "face_mismatch"
    if any(far(join_mean, step) for step in steps):
        return "join_face_differs_from_gaze_steps"
    return None


def _log_join_verify(gaze_session_id, ok, detail, distance=None,
                     max_enrolled_distance=None, template=None,
                     face_counts=None, frame_sizes=None):
    """One JOIN_VERIFY line per join-verify outcome. faces= is MediaPipe's
    face count per submitted frame (capped at 2), e.g. 1,1,0,1,1."""
    counts = list(face_counts or [])
    sizes = sorted({f"{w}x{h}" for w, h in (frame_sizes or [])})
    sessions.GAZE_LOGGER.info(
        "JOIN_VERIFY session=%s result=%s detail=%s join_distance=%s "
        "max_enrolled_distance=%s threshold=%.2f frames=%d faces=%s "
        "single_face_frames=%d frame_size=%s %s test_mode=%s",
        sessions.gaze_session_tag(gaze_session_id),
        "PASS" if ok else "FAIL",
        str(detail)[:64],
        _log_number(distance),
        _log_number(max_enrolled_distance),
        JOIN_FACE_MATCH_THRESHOLD,
        len(counts),
        ",".join(str(count) for count in counts) or "-",
        sum(1 for count in counts if count == 1),
        "/".join(sizes) or "-",
        _log_template_provenance(template or {}),
        liveness_thresholds.LIVENESS_TEST_MODE,
    )


# New gaze sessions per user. The per-session try limits (sessions.
# GAZE_JOIN_MAX_SEQUENCES) are worthless if a user can reload the page and
# get a fresh session with fresh tries, so creating sessions is limited too:
# at most GAZE_JOIN_MAX_NEW_SESSIONS (join) / GAZE_ENROLL_MAX_NEW_SESSIONS
# (enrollment) per GAZE_NEW_SESSION_WINDOW_SECONDS, counted per phone.
GAZE_NEW_SESSION_WINDOW_SECONDS = sessions._positive_int_env("GAZE_NEW_SESSION_WINDOW_SECONDS", 600)
GAZE_JOIN_MAX_NEW_SESSIONS = sessions._positive_int_env("GAZE_JOIN_MAX_NEW_SESSIONS", 3)
GAZE_ENROLL_MAX_NEW_SESSIONS = sessions._positive_int_env("GAZE_ENROLL_MAX_NEW_SESSIONS", 6)
GAZE_TOO_MANY_DETAIL = "too_many_gaze_attempts"
_gaze_session_limiter = SlidingWindowRateLimiter(GAZE_NEW_SESSION_WINDOW_SECONDS)


def _consume_new_gaze_session(phone, enrollment):
    """Count one new gaze session for this user, or answer 429
    (too_many_gaze_attempts, with Retry-After) when they used them all."""
    kind = "enroll" if enrollment else "join"
    limit = GAZE_ENROLL_MAX_NEW_SESSIONS if enrollment else GAZE_JOIN_MAX_NEW_SESSIONS
    try:
        _gaze_session_limiter.consume(f"gaze-new:{phone}", kind, 1, limit)
    except RateLimitExceeded:
        retry_after = _gaze_session_limiter.retry_after(f"gaze-new:{phone}", kind)
        sessions.GAZE_LOGGER.info(
            "GAZE_SESSION_LIMIT kind=%s limit=%d window_s=%d retry_after_s=%d "
            "result=REFUSED",
            kind, limit, GAZE_NEW_SESSION_WINDOW_SECONDS, retry_after,
        )
        raise HTTPException(
            status_code=429,
            detail=GAZE_TOO_MANY_DETAIL,
            headers={"Retry-After": str(retry_after)},
        )


def _do_gaze_challenge(phone, dot_count):
    session_id, session = sessions.create_gaze_session(
        phone=phone,
        dot_count=dot_count,
    )
    return {"session_id": session_id, "dot_count": session["dot_count"]}


def _do_gaze_reveal(session_id, index, phone):
    session = sessions.SESSIONS.get(session_id)
    if session is not None:
        sessions.assert_owner(session, phone)
    return sessions.reveal_gaze(session_id, index)


# Gaze capture timing (client Date.now() ms against server time.time() ms).
# Client and server clocks differ by GAZE_CLOCK_SKEW_MS at most; the last
# frame reaches the server within GAZE_MAX_UPLOAD_DELAY_MS of its capture;
# one capture spans at most GAZE_MAX_CAPTURE_MS (the client's is ~2.5 s).
GAZE_CLOCK_SKEW_MS = float(os.getenv("GAZE_CLOCK_SKEW_MS", "3000"))
GAZE_MAX_UPLOAD_DELAY_MS = float(os.getenv("GAZE_MAX_UPLOAD_DELAY_MS", "15000"))
GAZE_MAX_CAPTURE_MS = float(os.getenv("GAZE_MAX_CAPTURE_MS", "10000"))
GAZE_TIMING_REJECTED = "invalid_timing"


def gaze_timing_rejection(timestamps, target_shown_at, revealed_at_ms, now_ms,
                          frame_count, skew_ms=None):
    """None when a gaze capture's timing is plausible, else the reason.

    The target must have appeared after the server revealed it and not in
    the future; frame timestamps must be one per frame, strictly
    increasing, straddle target_shown_at, start after the reveal, and end
    recently (consistent with the upload time). Each comparison between the
    client and server clocks allows skew_ms (GAZE_CLOCK_SKEW_MS)."""
    skew = GAZE_CLOCK_SKEW_MS if skew_ms is None else skew_ms
    timestamps = list(timestamps or ())
    if target_shown_at is None:
        return "missing_target_shown_at"
    if not timestamps or len(timestamps) != frame_count:
        return "missing_frame_timestamps"
    if any(later <= earlier for earlier, later in zip(timestamps, timestamps[1:])):
        return "non_monotonic_frame_timestamps"
    if not timestamps[0] <= target_shown_at <= timestamps[-1]:
        return "target_shown_outside_capture"
    if revealed_at_ms is None:
        return "target_never_revealed"
    if target_shown_at < revealed_at_ms - skew:
        return "target_shown_before_reveal"
    if timestamps[0] < revealed_at_ms - skew:
        return "capture_started_before_reveal"
    if target_shown_at > now_ms + skew or timestamps[-1] > now_ms + skew:
        return "timestamp_in_future"
    if now_ms - timestamps[-1] > GAZE_MAX_UPLOAD_DELAY_MS + skew:
        return "stale_upload"
    if timestamps[-1] - timestamps[0] > GAZE_MAX_CAPTURE_MS:
        return "capture_too_long"
    return None


def _log_gaze_timing(session_id, index, attempt, reason, timestamps, target_shown_at,
                     revealed_at_ms, now_ms):
    """One GAZE_TIMING line per evaluated verify: the clock offsets behind
    the decision, so GAZE_CLOCK_SKEW_MS can be tuned from real logs."""
    timestamps = list(timestamps or ())

    def offset(later, earlier):
        if later is None or earlier is None:
            return "N/A"
        return f"{later - earlier:.0f}"

    sessions.GAZE_LOGGER.info(
        "GAZE_TIMING session=%s index=%d attempt=%s result=%s reason=%s frames=%d "
        "shown_after_reveal_ms=%s capture_start_after_reveal_ms=%s "
        "upload_lag_ms=%s capture_ms=%s skew_ms=%.0f calibration=%s",
        sessions.gaze_session_tag(session_id), index, attempt,
        "REJECTED" if reason else "OK", reason or "-", len(timestamps),
        offset(target_shown_at, revealed_at_ms),
        offset(timestamps[0] if timestamps else None, revealed_at_ms),
        offset(now_ms, timestamps[-1] if timestamps else None),
        offset(timestamps[-1] if timestamps else None, timestamps[0] if timestamps else None),
        GAZE_CLOCK_SKEW_MS,
        sessions.gaze_log_calibration(sessions.SESSIONS.get(session_id)),
    )


def _do_gaze_verify(session_id, index, frames, timestamps, phone, target_shown_at=None):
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
    enrollment_session_id = session.get("enrollment_session_id")
    if enrollment_session_id:
        enrollment_session = sessions.get_session(enrollment_session_id)
        consent = (
            enrollment_session.get("enrollment_consent")
            if enrollment_session is not None else None
        )
        if (
            enrollment_session is None
            or not isinstance(consent, dict)
            or consent.get("version") != ENROLLMENT_CONSENT_VERSION
            or not isinstance(consent.get("consented_at"), datetime)
        ):
            return {"ok": False, "detail": "enrollment_consent_required"}
        sessions.assert_owner(enrollment_session, phone)

    last_targets = session["last_revealed_target"]
    if index < 0 or index >= len(last_targets):
        if debug:
            print(f"GAZE index={index} frames={len(frames)} decoded=0 faces=0 iris=0 "
                  f"target=? result=FAIL(invalid_index)")
        return {"ok": False, "detail": "invalid_index"}

    calibration = sessions.is_gaze_calibration(session)
    expected_index = next(
        (
            position
            for position, result in enumerate(session["gaze_results"])
            # A calibration run moves on after every dot, passed or not.
            if (result is None if calibration else result is not True)
        ),
        None,
    )
    if index != expected_index and not sessions.gaze_session_dead_reason(session):
        return {"ok": False, "detail": "invalid_challenge_order"}

    # One verify per reveal. Verify against the target most recently REVEALED
    # for this index
    # (not a fixed pre-sampled one — see sessions.reveal_gaze()'s replay-
    # resistance re-roll), so a client that verifies before ever revealing
    # can't guess/replay a position that was never actually shown.
    attempt, refusal = sessions.begin_gaze_verify(session, index)
    if refusal is not None:
        if debug:
            print(f"GAZE index={index} frames={len(frames)} decoded=0 faces=0 iris=0 "
                  f"target=? result=FAIL({refusal})")
        _log_gaze_attempt(
            session_id, session, index, None, False, refusal, len(frames),
        )
        return _gaze_verify_response(session, index, False, refusal)

    target_x, target_y = last_targets[index]

    if not frames:
        if debug:
            print(f"GAZE index={index} frames=0 decoded=0 faces=0 iris=0 "
                  f"target=({target_x:.4f},{target_y:.4f}) result=FAIL(no_frames)")
        return _finish_gaze_attempt(
            session_id, session, index, attempt, False, "No frames received", 0,
            target=(target_x, target_y),
        )

    # Timing before any CV: a capture without a plausible target time, or
    # one that doesn't fit the server's reveal and the upload, is a failed
    # attempt (the reason is logged; the client sees invalid_timing).
    now_ms = time.time() * 1000
    revealed_at_ms = (session.get("gaze_revealed_at") or [None] * (index + 1))[index]
    timing_reason = gaze_timing_rejection(
        timestamps, target_shown_at, revealed_at_ms, now_ms, len(frames),
    )
    _log_gaze_timing(session_id, index, attempt, timing_reason, timestamps,
                     target_shown_at, revealed_at_ms, now_ms)
    if timing_reason is not None:
        return _finish_gaze_attempt(
            session_id, session, index, attempt, False, GAZE_TIMING_REJECTED,
            len(frames), target=(target_x, target_y),
            gaze_detail={"reason": timing_reason},
        )

    landmarks_sequence = []
    decoded_frames = []
    face_counts = []
    face_boxes = []
    frontal = []
    for i, dataurl in enumerate(frames):
        frame = _decode_frame(dataurl)
        if frame is None:
            return _finish_gaze_attempt(
                session_id, session, index, attempt, False, "invalid_frame",
                len(frames), target=(target_x, target_y),
            )
        decoded_frames.append(frame)

        # MediaPipe runs on every frame anyway; its face count (capped at 2)
        # drives the per-frame face rules, dlib only sees a few samples.
        landmarks, face_count = cv_engine.extract_landmarks_with_face_count(frame)
        face_counts.append(face_count)
        face_boxes.append(
            cv_engine.face_box(landmarks, frame.shape[1], frame.shape[0])
            if face_count == 1 else None
        )
        frontal.append(cv_engine.is_identity_frontal(landmarks))
        # One entry per frame (None without a face), aligned with timestamps.
        landmarks_sequence.append(landmarks)

        if debug:
            h, w = frame.shape[:2]
            if landmarks is None:
                print(f"GAZE[{index}] frame={i} decoded=True dims=({h}x{w}) landmarks=None")
            else:
                aspect = w / h
                gx, gy = cv_engine.estimate_gaze(landmarks, aspect)
                closed = cv_engine.is_closed_eye_gaze(landmarks, (gx, gy), aspect)
                lid = (
                    cv_engine.eye_lid_gap(landmarks)
                    if len(landmarks) >= 478 else float("nan")
                )
                ratio = cv_engine.eye_openness(landmarks, aspect)
                ratio = float("nan") if ratio is None else ratio
                pose = cv_engine.head_pose_proxies(landmarks) or (float("nan"),) * 2
                print(f"GAZE[{index}] frame={i} decoded=True dims=({h}x{w}) "
                      f"landmarks={len(landmarks)} gaze=({gx:.4f},{gy:.4f}) "
                      f"lid_gap={lid:.4f} eye_openness={ratio:.4f} closed_eye={closed} "
                      f"yaw={pose[0]:.3f} pitch={pose[1]:.3f}")
    decoded_count = len(decoded_frames)
    height, width = decoded_frames[0].shape[:2]

    # The capture is timed (checked above): judged against the frames from
    # before the target appeared (the client's fixation dot).
    gaze_detail = cv_engine.gaze_check_detail(
        landmarks_sequence, target_x, target_y,
        timestamps=list(timestamps),
        target_shown_at=target_shown_at,
        frame_aspect=width / height,
    )
    gaze_passed = gaze_detail["passed"]

    if debug:
        _log_gaze_debug_metrics(
            index, len(frames), decoded_count,
            [lm for lm in landmarks_sequence if lm is not None],
            target_x, target_y, gaze_detail,
        )

    check = (
        {"status": "not_applicable", "samples": [], "frames": len(decoded_frames)}
        if calibration
        else _gaze_step_face_check(
            session, decoded_frames, face_counts, face_boxes, phone, frontal=frontal,
        )
    )

    # Enforced in every mode: LIVENESS_TEST_MODE only relaxes action-prompt
    # thresholds, never face matching. The MediaPipe face rules decide this
    # attempt now; the dlib identity check finishes in the background.
    counted = True
    if check["status"] in ("pending", "not_applicable") and gaze_detail.get("counted") is False:
        # The face was turned too far to judge the eyes: not a failed
        # attempt. The sequence goes on, the same dot is shown again with a
        # new target and the user is asked to face the camera (the identity
        # check below still runs).
        counted = False
        passed = False
        detail = "face_the_camera"
    elif check["status"] in ("pending", "not_applicable"):
        passed = gaze_passed
        detail = "Gaze tracked to target" if passed else "Gaze did not track to target"
    else:
        passed = False
        detail = check["status"]

    response = _finish_gaze_attempt(
        session_id, session, index, attempt, passed, detail, len(frames),
        gaze_detail=gaze_detail,
        identity=check,
        target=(target_x, target_y),
        counted=counted,
    )
    if check["samples"]:
        # Every attempt's samples are identity-checked, passed or not, so a
        # different face kills the session even on a missed dot.
        _start_gaze_identity_job(session_id, session, index, attempt, passed, check)
        response["identity_pending"] = True
    return response


# dlib runs on this many evenly spaced single-face frames per gaze step,
# plus both frames around every face-box jump (cv_engine.face_box_jumps).
GAZE_IDENTITY_SAMPLE_FRAMES = 3
# The same for the join frames.
JOIN_IDENTITY_SAMPLE_FRAMES = 3
# At least this share of a step's frames must show exactly one face.
# Frames with no face below that are tolerated (blinks, motion blur).
GAZE_MIN_SINGLE_FACE_FRACTION = 0.8
# How long /call/join-verify waits for a session's background face checks.
GAZE_IDENTITY_WAIT_SECONDS = 60.0
# A session killed for one of these reasons reports it from join-verify.
# Since e6029c1 enrollment templates are dlib at MediaPipe's face box, the
# same path gaze/join use. Older templates came from dlib's own HOG detector
# box, which encodes the same face at a measurably different point, so a
# borderline user can drift past the 0.6 match threshold. No encoder marker
# is stored, so the full verification date is the evidence (commit time; a
# server still running older code after it would be misclassified).
MEDIAPIPE_BOX_ENCODER_SINCE = datetime(2026, 11, 29, 9, 25, 30, tzinfo=timezone.utc)


def _new_template_provenance(recorded_at=None):
    """The face_encoding_provenance stored with a new face template."""
    return {
        **FACE_TEMPLATE_PROVENANCE,
        "recorded_at": recorded_at or datetime.now(timezone.utc),
    }


def _stored_template_marker(user):
    """The user's face_encoding_provenance if it is a well-formed marker."""
    marker = user.get("face_encoding_provenance")
    if (
        isinstance(marker, dict)
        and type(marker.get("version")) is int
        and isinstance(marker.get("encoder"), str)
        and isinstance(marker.get("box_source"), str)
    ):
        return marker
    return None


def _template_provenance(user):
    """How the stored face template was made, for logs.

    A template with a face_encoding_provenance marker (enrolled since the
    marker was added) is described by it: "mediapipe_box" for the current
    MediaPipe-box dlib encoder, else the marker's box_source. Older
    templates keep the date inference: "predates_mediapipe_box" (fully
    verified before e6029c1), "mediapipe_box" (verified after it), or
    "unknown" (no verification date, e.g. a development partial
    enrollment). "source" says which of the two it was."""
    if not isinstance(user, dict):
        return {"encoder": "unknown", "verified_at": None, "source": "inferred"}
    identity = user.get("identity_verification")
    verified_at = identity.get("verified_at") if isinstance(identity, dict) else None
    if isinstance(verified_at, datetime) and verified_at.tzinfo is None:
        verified_at = verified_at.replace(tzinfo=timezone.utc)  # pymongo: naive UTC
    marker = _stored_template_marker(user)
    if marker is not None:
        encoder = (
            "mediapipe_box"
            if marker["encoder"] == FACE_TEMPLATE_PROVENANCE["encoder"]
            and marker["box_source"] == FACE_TEMPLATE_PROVENANCE["box_source"]
            else marker["box_source"]
        )
        return {
            "encoder": encoder,
            "verified_at": verified_at if isinstance(verified_at, datetime) else None,
            "source": "marker",
            "marker_version": marker["version"],
        }
    if not isinstance(verified_at, datetime):
        return {"encoder": "unknown", "verified_at": None, "source": "inferred"}
    encoder = (
        "predates_mediapipe_box" if verified_at < MEDIAPIPE_BOX_ENCODER_SINCE
        else "mediapipe_box"
    )
    return {"encoder": encoder, "verified_at": verified_at, "source": "inferred"}


def _log_template_provenance(provenance):
    verified_at = provenance.get("verified_at")
    return (
        f"template_encoder={provenance.get('encoder', 'unknown')} "
        f"template_verified_at={verified_at.isoformat() if verified_at else '-'} "
        f"template_provenance={provenance.get('source', 'inferred')}"
    )


JOIN_REPORTED_DEAD_REASONS = frozenset({
    "face_mismatch", "face_inconsistent_across_steps", "gaze_identity_unverified",
})

# Enrollment steps encode this many evenly spaced identity-quality frames.
ENROLLMENT_IDENTITY_SAMPLE_FRAMES = 3

# Identity-quality frames for enrollment (steps and heartbeat samples). dlib
# encodings of turned, moving, eyes-closed or mouth-open frames drift far from
# the same person's frontal template (live session 7577519e: 0.68-0.82 during
# nod/turn prompts, 0.15-0.19 for the same face in the gaze check a minute
# later). A measure that can't be computed (partial landmarks) excludes nothing.
# - |yaw proxy| at most ENROLL_IDENTITY_MAX_ABS_YAW (turn prompts pass at 0.08,
#   neutral frames read up to ~0.09 live);
# - pitch proxy within ENROLL_IDENTITY_MAX_PITCH_DEVIATION of the step's median
#   (the proxy is not centred on 0: neutral reads 0.10-0.19);
# - face-box centre moved at most ENROLL_IDENTITY_MAX_MOTION box widths to
#   either neighbouring frame;
# - eyes open (cv_engine.eye_openness >= GAZE_CLOSED_EYE_RATIO);
# - lips at most ENROLL_IDENTITY_MAX_MOUTH_OPENING apart (normalized y; the
#   nod_open_mouth prompt counts 0.025 as open).
ENROLL_IDENTITY_MAX_ABS_YAW = float(os.getenv("ENROLL_IDENTITY_MAX_ABS_YAW", "0.12"))
ENROLL_IDENTITY_MAX_PITCH_DEVIATION = float(
    os.getenv("ENROLL_IDENTITY_MAX_PITCH_DEVIATION", "0.10")
)
ENROLL_IDENTITY_MAX_MOTION = float(os.getenv("ENROLL_IDENTITY_MAX_MOTION", "0.03"))
ENROLL_IDENTITY_MAX_MOUTH_OPENING = float(
    os.getenv("ENROLL_IDENTITY_MAX_MOUTH_OPENING", "0.025")
)
# A step with fewer identity-quality frames than this skips its face check
# (identity=insufficient_frames) instead of counting a mismatch.
ENROLL_IDENTITY_MIN_FRAMES = 2


def _identity_frame_quality(landmark_frames, face_boxes, frame_aspect):
    """One dict per frame: ok, yaw, pitch, motion, eye_openness,
    mouth_opening and why (the first failed criterion, or None)."""
    poses = [cv_engine.head_pose_proxies(lm) if lm else None for lm in landmark_frames]
    pitches = [
        pose[1] for pose, box in zip(poses, face_boxes)
        if pose is not None and box is not None
    ]
    neutral_pitch = sessions._median(pitches) if len(pitches) > 1 else None
    centres = [
        None if box is None
        else ((box[1] + box[3]) / 2.0, (box[0] + box[2]) / 2.0, max(1, box[1] - box[3]))
        for box in face_boxes
    ]
    out = []
    for position, (landmarks, box) in enumerate(zip(landmark_frames, face_boxes)):
        quality = {"ok": False, "yaw": None, "pitch": None, "motion": None,
                   "eye_openness": None, "mouth_opening": None, "why": None}
        out.append(quality)
        if landmarks is None or box is None:
            quality["why"] = "no_single_face"
            continue
        if poses[position] is not None:
            quality["yaw"], quality["pitch"] = poses[position]
        x, y, width = centres[position]
        shifts = [
            math.hypot(centres[n][0] - x, centres[n][1] - y) / width
            for n in (position - 1, position + 1)
            if 0 <= n < len(centres) and centres[n] is not None
        ]
        quality["motion"] = max(shifts) if shifts else None
        quality["eye_openness"] = cv_engine.eye_openness(landmarks, frame_aspect)
        try:
            quality["mouth_opening"] = float(getMouthOpening(landmarks))
        except (AttributeError, IndexError, TypeError, ValueError):
            quality["mouth_opening"] = None
        reasons = []
        if quality["yaw"] is not None and abs(quality["yaw"]) > ENROLL_IDENTITY_MAX_ABS_YAW:
            reasons.append("turned")
        if quality["pitch"] is not None and (
            abs(quality["pitch"] - neutral_pitch) > ENROLL_IDENTITY_MAX_PITCH_DEVIATION
            if neutral_pitch is not None
            else abs(quality["pitch"]) > cv_engine.IDENTITY_MAX_ABS_PITCH
        ):
            reasons.append("pitched")
        if quality["motion"] is not None and quality["motion"] > ENROLL_IDENTITY_MAX_MOTION:
            reasons.append("moving")
        if (
            quality["eye_openness"] is not None
            and quality["eye_openness"] < cv_engine.GAZE_CLOSED_EYE_RATIO
        ):
            reasons.append("eyes_closed")
        if (
            quality["mouth_opening"] is not None
            and quality["mouth_opening"] > ENROLL_IDENTITY_MAX_MOUTH_OPENING
        ):
            reasons.append("mouth_open")
        quality["ok"] = not reasons
        quality["why"] = reasons[0] if reasons else None
    return out


def _enrollment_identity_positions(quality, face_boxes, breaks=()):
    """(positions, jump_count): ENROLLMENT_IDENTITY_SAMPLE_FRAMES evenly
    spaced identity-quality frames, plus, for every face-box jump and excused
    face loss without a chosen frame on one side, the nearest identity-quality
    frame on that side (a still, frontal frame, never a mid-motion one), so
    the same face is still checked before and after it."""
    usable = [position for position, item in enumerate(quality) if item["ok"]]
    cap = IDENTITY_MAX_SAMPLES_PER_STEP
    chosen = [
        usable[i] for i in _evenly_spaced(len(usable), min(ENROLLMENT_IDENTITY_SAMPLE_FRAMES, cap))
    ]
    jumps = cv_engine.face_box_jumps(face_boxes)
    for before, after in [*jumps, *breaks]:
        if not any(p <= before for p in chosen):
            side = max((p for p in usable if p <= before), default=None)
            if side is not None and len(chosen) < cap:
                chosen.append(side)
        if not any(p >= after for p in chosen):
            side = min((p for p in usable if p >= after), default=None)
            if side is not None and len(chosen) < cap:
                chosen.append(side)
    return sorted(set(chosen)), len(jumps)


def _step_identity_distances(encoded, stored, references, brackets=()):
    """Per-sample and step distances for one enrollment step.

    encoded: [(position, encoding)]. Each sample is compared with
    - the stored template (re-enrollment),
    - the session's references (heartbeat samples, other steps): the median
      of its distances to them,
    - with neither, the element-wise median of this step's samples (a robust
      centre: one odd sample does not move it).
    The step is judged by the MEDIAN over its samples of each comparison, so
    one blurred frame no longer fails it. Separately, for every face-box jump
    or excused face loss (before, after) with samples on both sides, the
    median distance between the samples before and after it must also pass:
    the same face on both sides (a swap hidden in the movement).
    Returns (step_distance, per_sample [(position, distance)], parts, inliers)
    where parts holds the medians ("template", "references", "self",
    "continuity"; None when not computed), step_distance is the largest of
    them, and inliers are the encodings whose own distance passed."""
    vectors = [np.asarray(encoding, dtype=float) for _position, encoding in encoded]
    centre = np.median(np.stack(vectors), axis=0) if vectors else None
    rows = []
    for (position, encoding), vector in zip(encoded, vectors):
        t = sessions.l2_distance(stored, encoding) if stored is not None else None
        r = (
            sessions._median([sessions.l2_distance(ref, encoding) for ref in references])
            if references else None
        )
        c = (
            float(np.linalg.norm(vector - centre))
            if stored is None and not references else None
        )
        rows.append((position, encoding, t, r, c))

    def median_of(index):
        values = [row[index] for row in rows if row[index] is not None]
        return sessions._median(values) if values else None

    continuity = []
    for before, after in brackets:
        left = [row[1] for row in rows if row[0] <= before]
        right = [row[1] for row in rows if row[0] >= after]
        if left and right:
            continuity.append(sessions._median([
                sessions.l2_distance(a, b) for a in left for b in right
            ]))
    parts = {
        "template": median_of(2),
        "references": median_of(3),
        "self": median_of(4),
        "continuity": max(continuity) if continuity else None,
    }
    per_sample = [
        (row[0], max([v for v in row[2:] if v is not None], default=None)) for row in rows
    ]
    inliers = [
        row[1] for row, (_position, distance) in zip(rows, per_sample)
        if distance is None or distance < sessions.IDENTITY_MAX_DISTANCE
    ]
    present = [value for value in parts.values() if value is not None]
    return (max(present) if present else None), per_sample, parts, inliers


def _identity_log_detail(per_sample, quality, parts, qualifying, rejected):
    """samples=pos:distance/yaw/pitch/motion,... worst_sample=pos and the
    medians behind the decision, for the ENROLL_FACE_MATCH line."""
    def number(value, digits=3):
        return "N/A" if value is None else f"{value:.{digits}f}"

    samples = ",".join(
        f"{position}:{number(distance, 4)}/y{number(quality[position]['yaw'])}"
        f"/p{number(quality[position]['pitch'])}/m{number(quality[position]['motion'])}"
        for position, distance in per_sample
    )
    scored = [(distance, position) for position, distance in per_sample if distance is not None]
    worst = max(scored)[1] if scored else "-"
    return (
        f"identity=checked qualifying_frames={qualifying} rejected={rejected} "
        f"template_median={number(parts['template'], 4)} "
        f"reference_median={number(parts['references'], 4)} "
        f"self_median={number(parts['self'], 4)} "
        f"continuity_median={number(parts['continuity'], 4)} "
        f"samples={samples or '-'} worst_sample={worst}"
    )


def _rejected_summary(quality):
    counts = {}
    for item in quality:
        if not item["ok"]:
            counts[item["why"]] = counts.get(item["why"], 0) + 1
    return ",".join(f"{why}:{count}" for why, count in sorted(counts.items())) or "-"
ENROLLMENT_MIN_SINGLE_FACE_FRACTION = 0.8

# One worker runs ALL dlib work (gaze/join identity, enrollment step
# samples, enrollment monitor samples): dlib calls serialize on face_utils'
# lock anyway, and keeping them off request threads and session locks means
# an enrollment heartbeat never waits behind an encode.
_FACE_WORK_EXECUTOR = ThreadPoolExecutor(
    max_workers=1, thread_name_prefix="face-work",
)


def _encode_face_samples(samples):
    """dlib at MediaPipe's box for each (position, frame, box): a list of
    (position, encoding or None, error or None). Runs on the face worker."""
    out = []
    for position, frame, box in samples:
        try:
            out.append((position, validate_face_encoding(
                ml_signals.compute_encoding_at(frame, box)), None))
        except FaceEncodingError as exc:
            out.append((position, None, str(exc)))
    return out


def _evenly_spaced(count, samples):
    """Up to `samples` evenly spaced positions in range(count), ends included."""
    if count <= samples:
        return list(range(count))
    return sorted({
        math.floor(position * (count - 1) / (samples - 1) + 0.5)
        for position in range(samples)
    })


# Upper bound on dlib samples per step (regular + jump/face-loss brackets):
# at ~1-3 s per encode one step once took 24 s for 10 samples.
IDENTITY_MAX_SAMPLES_PER_STEP = max(
    1, int(os.getenv("IDENTITY_MAX_SAMPLES_PER_STEP", "6")),
)


def _face_sample_positions(face_boxes, samples, frontal=None, breaks=()):
    """Frames dlib must encode, all single-face AND near-frontal
    (`frontal[i]`, see cv_engine.is_identity_frontal; None = all frontal):

    - `samples` evenly spaced frontal frames, then
    - for every face-box jump and every excused face loss in `breaks` (a
      (before, after) frame pair), the NEAREST frontal frame on each side,
      never the extreme frames themselves, so the same face must be on both
      sides of a jump or a loss,

    at most IDENTITY_MAX_SAMPLES_PER_STEP in all (regular samples first).
    Returns (positions, jump_count)."""
    usable = [
        position for position, box in enumerate(face_boxes)
        if box is not None and (frontal is None or frontal[position])
    ]
    cap = IDENTITY_MAX_SAMPLES_PER_STEP
    chosen = [usable[i] for i in _evenly_spaced(len(usable), min(samples, cap))]
    jumps = cv_engine.face_box_jumps(face_boxes)
    for before, after in [*jumps, *breaks]:
        sides = (
            max((p for p in usable if p <= before), default=None),
            min((p for p in usable if p >= after), default=None),
        )
        for position in sides:
            if position is not None and position not in chosen and len(chosen) < cap:
                chosen.append(position)
    return sorted(chosen), len(jumps)


def _excused_face_loss(prompt, face_counts, frame_times):
    """For a head-turn/nod prompt: every run of frames without a face that
    has a single face just before and just after it, and lasts at most
    sessions.HEAD_MOVE_FACE_LOSS_MAX_MS (last face seen -> face seen again).
    Returns (excused frame positions, [(before, after)] brackets). A run at
    the start or end of the capture, or any run for another prompt, is never
    excused."""
    if not sessions.is_head_movement_prompt(prompt):
        return set(), []
    excused, brackets = set(), []
    position, count = 0, len(face_counts)
    while position < count:
        if face_counts[position] != 0:
            position += 1
            continue
        start = position
        while position < count and face_counts[position] == 0:
            position += 1
        before, after = start - 1, position
        if before < 0 or after >= count:
            continue
        if face_counts[before] != 1 or face_counts[after] != 1:
            continue
        if frame_times[after] - frame_times[before] <= sessions.HEAD_MOVE_FACE_LOSS_MAX_MS:
            excused.update(range(start, after))
            brackets.append((before, after))
    return excused, brackets


def _frontal_flags(landmark_frames):
    return [cv_engine.is_identity_frontal(landmarks) for landmarks in landmark_frames]


def _gaze_step_face_check(session, decoded_frames, face_counts, face_boxes, phone,
                          frontal=None):
    """The synchronous part of a JOIN gaze step's face rules (MediaPipe face
    count on every frame), plus the frames the background dlib check needs.

    status, in order: "not_applicable" (enrollment gaze session: no enrolled
    face yet; it never gets step encodings, so it can never be claimed for a
    join), "not_enrolled" / "invalid_enrollment", "multiple_faces_detected"
    (any frame), "no_face_detected" (fewer than GAZE_MIN_SINGLE_FACE_FRACTION
    of frames show exactly one face), else "pending" for the dlib check.
    Samples are returned whenever the enrolled face is known, even when the
    attempt already failed, so a different face still kills the session.
    """
    frame_count = len(decoded_frames)
    boxed = [position for position, box in enumerate(face_boxes) if box is not None]
    check = {
        "status": "not_applicable",
        "samples": [],
        "enrolled": None,
        "frames": frame_count,
        "single_face_frames": len(boxed),
        "sampled": 0,
        "face_jumps": 0,
        "template": {"encoder": "unknown", "verified_at": None},
    }
    if session.get("enrollment_session_id"):
        return check

    user = users_collection.find_one({"phone": phone})
    check["template"] = _template_provenance(user)
    if user is None or not user.get("face_encoding"):
        check["status"] = "not_enrolled"
        return check
    try:
        check["enrolled"] = validate_face_encoding(user["face_encoding"])
    except FaceEncodingError:
        check["status"] = "invalid_enrollment"
        return check

    positions, jumps = _face_sample_positions(
        face_boxes, GAZE_IDENTITY_SAMPLE_FRAMES, frontal=frontal,
    )
    check["samples"] = [
        (position, decoded_frames[position], face_boxes[position])
        for position in positions
    ]
    check["sampled"] = len(positions)
    check["face_jumps"] = jumps

    if any(faces >= 2 for faces in face_counts):
        check["status"] = "multiple_faces_detected"
    elif (
        frame_count == 0
        or not boxed
        or len(boxed) < GAZE_MIN_SINGLE_FACE_FRACTION * frame_count
    ):
        check["status"] = "no_face_detected"
    elif not positions:
        # Faces, but none frontal enough to identify: a retryable miss.
        check["status"] = "no_frontal_face"
    else:
        check["status"] = "pending"
    return check


def _start_gaze_identity_job(session_id, session, index, attempt, passed, check):
    job = _FACE_WORK_EXECUTOR.submit(
        _run_gaze_identity_job,
        session_id, session, index, attempt, passed,
        check["enrolled"], check["samples"], check["face_jumps"],
        check.get("template"),
    )
    sessions.add_gaze_identity_job(session, job)
    return job


def _run_gaze_identity_job(session_id, session, index, attempt, passed,
                           enrolled, samples, face_jumps, template=None):
    """`attempt` is the sequence the step belonged to."""
    started = time.perf_counter()
    try:
        outcome = _gaze_identity_outcome(
            session, index, passed, enrolled, samples, sequence=attempt,
        )
    except Exception:
        logger.exception(
            "Gaze identity check failed session=%s index=%d.",
            sessions.gaze_session_tag(session_id), index,
        )
        sessions.kill_gaze_session(session, "gaze_identity_unverified")
        outcome = {"status": "identity_check_error"}
    sessions.GAZE_LOGGER.info(
        "GAZE_IDENTITY session=%s index=%d sequence=%s/%s attempt_passed=%s "
        "status=%s sampled=%d face_jumps=%d max_enrolled_distance=%s "
        "max_step_distance=%s threshold=%.2f %s duration_ms=%.0f dead_reason=%s",
        sessions.gaze_session_tag(session_id),
        index,
        attempt,
        sessions.gaze_sequence_limit(session) or "unlimited",
        passed,
        outcome["status"],
        len(samples),
        face_jumps,
        _log_number(outcome.get("max_enrolled_distance")),
        _log_number(outcome.get("max_step_distance")),
        JOIN_FACE_MATCH_THRESHOLD,
        _log_template_provenance(template or {}),
        (time.perf_counter() - started) * 1000,
        sessions.gaze_session_dead_reason(session) or "-",
    )
    return outcome


def _gaze_identity_outcome(session, index, passed, enrolled, samples, sequence=None):
    """dlib on the sampled frames at their MediaPipe boxes (no detector).

    A sampled face beyond JOIN_FACE_MATCH_THRESHOLD of the enrolled one, or
    a step mean beyond it of another finished step, kills the session. A
    passed step whose samples cannot all be encoded also kills it, since
    the step can never carry face evidence for the join.
    """
    outcome = {"status": "matched", "max_enrolled_distance": None,
               "max_step_distance": None}
    encodings = []
    failure = None
    for _position, frame, box in samples:
        try:
            encodings.append(validate_face_encoding(ml_signals.compute_encoding_at(frame, box)))
        except FaceEncodingError as exc:
            failure = failure or str(exc)

    if encodings:
        distances = [sessions.l2_distance(enrolled, value) for value in encodings]
        outcome["max_enrolled_distance"] = max(distances)
        if any(
            not math.isfinite(distance) or distance >= JOIN_FACE_MATCH_THRESHOLD
            for distance in distances
        ):
            sessions.kill_gaze_session(session, "face_mismatch")
            outcome["status"] = "face_mismatch"
            return outcome

    if failure is not None or not encodings:
        if passed:
            sessions.kill_gaze_session(session, "gaze_identity_unverified")
        outcome["status"] = failure or "no_face_detected"
        return outcome

    consistent, worst = sessions.store_gaze_step_encoding(
        session, index, _mean_encoding(encodings), JOIN_FACE_MATCH_THRESHOLD, passed,
        sequence=sequence,
    )
    outcome["max_step_distance"] = worst
    if not consistent:
        outcome["status"] = "face_inconsistent_across_steps"
    return outcome


def _await_gaze_identity(session, timeout=GAZE_IDENTITY_WAIT_SECONDS):
    """Block until every background face check of this session finished.
    Returns False if any is still running after `timeout` seconds."""
    jobs = sessions.gaze_identity_jobs(session)
    if not jobs:
        return True
    _done, pending = wait_for_futures(jobs, timeout=timeout)
    return not pending


def _gaze_verify_response(session, index, passed, detail, sequence=None,
                          sequence_failed=False):
    """The verify answer. `sequence` is the sequence this attempt belonged
    to; sequences_remaining counts the one the client continues with (the
    fresh one after a failure). next_index is the dot to reveal next: 0
    after a failed sequence, the same dot after an uncounted try or a
    refusal, the next dot after a pass."""
    dead_reason = sessions.gaze_session_dead_reason(session)
    response = {
        "ok": passed,
        "detail": detail,
        **sessions.gaze_sequence_fields(session),
        "sequence_failed": bool(sequence_failed),
        "session_dead": dead_reason is not None,
        "dead_reason": dead_reason,
    }
    if sequence is not None:
        response["sequence"] = sequence
    if dead_reason is None:
        response["next_index"] = 0 if sequence_failed else index + 1 if passed else index
    return response


def _finish_gaze_attempt(session_id, session, index, attempt, passed, detail,
                         frame_count, gaze_detail=None, identity=None,
                         step_encoding=None, target=None, counted=True):
    """Record one judged attempt. `attempt` is its sequence number. A counted
    failure ends the sequence (a fresh one starts at dot 0, or the session
    dies when it was the last); an uncounted one leaves the sequence going."""
    reason = (gaze_detail or {}).get("reason") or detail
    sequence_failed = (
        not passed and counted and not sessions.is_gaze_calibration(session)
    )
    tries = session.get("gaze_dot_tries") or []
    dot_try = tries[index] if 0 <= index < len(tries) else None  # before any reset
    sessions.record_gaze_result(
        session, index, passed, step_encoding=step_encoding, counted=counted,
        reason=str(reason).replace(" ", "_"),
    )
    _log_gaze_attempt(
        session_id, session, index, attempt, passed, detail, frame_count,
        gaze_detail=gaze_detail, identity=identity, target=target,
        counted=counted, sequence_failed=sequence_failed, dot_try=dot_try,
    )
    return _gaze_verify_response(
        session, index, passed, detail, sequence=attempt,
        sequence_failed=sequence_failed,
    )


def _log_number(value):
    return f"{value:.4f}" if isinstance(value, (int, float)) and math.isfinite(value) else "N/A"


def _log_target(target):
    if not target or len(target) != 2:
        return "N/A"
    return "({:.1f},{:.1f})".format(*target)


def _log_gaze_attempt(session_id, session, index, attempt, passed, detail,
                      frame_count, gaze_detail=None, identity=None, target=None,
                      counted=True, sequence_failed=False, dot_try=None):
    """One line per gaze-verify call, always on (not DEBUG_METRICS-gated).

    sequence= is the sequence this attempt belonged to (out of the
    session's limit) and dot_try= how often this dot was revealed in it.
    sequence_result= is FAILED_RESTARTED / FAILED_EXHAUSTED when this
    attempt ended its sequence, CONTINUES otherwise; next_sequence= is the
    session's sequence afterwards.

    dx/dy are cv_engine.gaze_check_detail()'s peak baseline-relative
    displacement, the same numbers the GAZE[i] debug line prints, so
    scripts/gaze_dx_distribution.py can read either format. dy_signed,
    dy_peak_up/down, the target, the frame counts and the reaction latency
    feed scripts/analyze_gaze_vertical.py. frames is what the client sent;
    baseline_frame_count / target_frame_count are the open-eye, non-outlier
    frames actually judged in each phase.
    """
    gaze_detail = gaze_detail or {}
    identity = identity or {}
    target = target or gaze_detail.get("target")
    sequence_limit = sessions.gaze_sequence_limit(session)
    attempt_label = f"{attempt}/{sequence_limit or 'unlimited'}"
    if not sequence_failed:
        sequence_outcome = "CONTINUES"
    elif sessions.gaze_session_dead_reason(session) == "attempts_exhausted":
        sequence_outcome = "FAILED_EXHAUSTED"
    elif sessions.gaze_session_dead_reason(session):
        sequence_outcome = "FAILED_DEAD"
    else:
        sequence_outcome = "FAILED_RESTARTED"
    sessions.GAZE_LOGGER.info(
        "GAZE_ATTEMPT session=%s index=%d sequence=%s dot_try=%s result=%s detail=%s "
        "target=%s gaze_passed=%s gaze_reason=%s dx=%s dy=%s dy_signed=%s "
        "dy_peak_up=%s dy_peak_down=%s x_required=%s y_required=%s "
        "reaction_ms=%s reaction_axis=%s min_reaction_ms=%s max_reaction_ms=%s "
        "frames=%d baseline_frame_count=%s target_frame_count=%s "
        "single_face_frames=%s sampled=%s face_jumps=%s identity=%s "
        "test_mode=%s x_min=%s y_min=%s off_axis_max=%s "
        "axis_eps=%s baseline_frames=%s min_frames=%s closed_eye_frames=%s "
        "eye_openness_min=%s eye_openness_median=%s eye_openness_max=%s "
        "closed_eye_ratio=%s outlier_frames=%s baseline=%s baseline_source=%s vertical_mode=%s "
        "median_abs_yaw=%s counted=%s sequence_result=%s next_sequence=%s "
        "calibration=%s dead_reason=%s",
        sessions.gaze_session_tag(session_id),
        index,
        attempt_label if attempt is not None else "-",
        dot_try if attempt is not None and dot_try is not None else "-",
        "PASS" if passed else "FAIL",
        str(detail).replace(" ", "_"),
        _log_target(target),
        gaze_detail.get("passed", "N/A"),
        gaze_detail.get("reason", "N/A"),
        _log_number(gaze_detail.get("dx")),
        _log_number(gaze_detail.get("dy")),
        _log_number(gaze_detail.get("dy_signed")),
        _log_number(gaze_detail.get("dy_peak_up")),
        _log_number(gaze_detail.get("dy_peak_down")),
        gaze_detail.get("x_required", "N/A"),
        gaze_detail.get("y_required", "N/A"),
        (
            f"{gaze_detail['reaction_ms']:.0f}"
            if isinstance(gaze_detail.get("reaction_ms"), (int, float))
            and math.isfinite(gaze_detail["reaction_ms"]) else "N/A"
        ),
        gaze_detail.get("reaction_axis") or "N/A",
        f"{gaze_detail.get('min_reaction_ms', cv_engine.GAZE_MIN_REACTION_MS):.0f}",
        f"{gaze_detail.get('max_reaction_ms', cv_engine.GAZE_MAX_REACTION_MS):.0f}",
        frame_count,
        gaze_detail.get("baseline_frame_count") if gaze_detail.get("baseline_frame_count") is not None else "N/A",
        gaze_detail.get("target_frame_count") if gaze_detail.get("target_frame_count") is not None else "N/A",
        identity.get("single_face_frames", "N/A"),
        identity.get("sampled", "N/A"),
        identity.get("face_jumps", "N/A"),
        identity.get("status", "N/A"),
        liveness_thresholds.LIVENESS_TEST_MODE,
        _log_number(gaze_detail.get(
            "x_threshold", cv_engine.GAZE_MOVEMENT_MIN_X,
        )),
        _log_number(gaze_detail.get(
            "y_threshold", cv_engine.GAZE_MOVEMENT_MIN_Y,
        )),
        _log_number(gaze_detail.get(
            "off_axis_tolerance", cv_engine.GAZE_OFF_AXIS_MAX_DRIFT,
        )),
        _log_number(gaze_detail.get(
            "axis_epsilon", cv_engine.GAZE_TARGET_AXIS_EPS,
        )),
        gaze_detail.get("baseline_frames", cv_engine.GAZE_BASELINE_FRAMES),
        gaze_detail.get("minimum_frames", cv_engine.MIN_FRAMES_FOR_GAZE_CHECK),
        gaze_detail.get("closed_eye_frames", "N/A"),
        _log_number(gaze_detail.get("eye_openness_min")),
        _log_number(gaze_detail.get("eye_openness_median")),
        _log_number(gaze_detail.get("eye_openness_max")),
        _log_number(gaze_detail.get("closed_eye_ratio", cv_engine.GAZE_CLOSED_EYE_RATIO)),
        gaze_detail.get("outlier_frames", "N/A"),
        (
            "({:.4f},{:.4f})".format(*gaze_detail["baseline"])
            if gaze_detail.get("baseline") else "N/A"
        ),
        gaze_detail.get("baseline_source", "N/A"),
        gaze_detail.get("vertical_mode", cv_engine.GAZE_VERTICAL_MODE),
        _log_number(gaze_detail.get("median_abs_yaw")),
        counted,
        sequence_outcome,
        sessions.gaze_sequence_label(session),
        sessions.gaze_log_calibration(session),
        sessions.gaze_session_dead_reason(session) or "-",
    )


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


@app.get("/config")
def public_config():
    """Non-secret runtime flags the frontend must surface (no auth).

    The frontend shows a warning banner whenever a verification test mode is
    on, so relaxed thresholds are not mistaken for real verification.
    """
    return {
        "liveness_test_mode": bool(liveness_thresholds.LIVENESS_TEST_MODE),
        "face_match_test_mode": bool(sessions.FACE_MATCH_TEST_MODE),
        "action_skip_allowed": _action_skip_allowed(),
    }


@app.get("/profile")
def get_profile(payload: dict = Depends(require_auth)):
    user = users_collection.find_one({"phone": payload["phone"]})
    if user is None:
        raise HTTPException(status_code=404, detail="profile_not_found")
    return {
        "identity_verification": _identity_verification_summary(user),
        "gaze_verification": {
            "status": "required_for_each_call",
            "required_dots": sessions.GAZE_JOIN_DOT_COUNT,
        },
        "behavioral_baseline": _behavioral_baseline_summary(user),
    }


@app.get("/enroll/challenge")
def enroll_challenge(payload: dict = Depends(require_auth)):
    return _do_challenge(payload["phone"])


@app.post("/enroll/consent")
def enroll_consent(
    request: EnrollmentConsentRequest,
    payload: dict = Depends(require_auth),
):
    try:
        return _do_enrollment_consent(
            request.session_id, payload["phone"], request.consent
        )
    except sessions.SessionOwnershipError:
        raise HTTPException(status_code=403, detail="session_not_owned")


@app.post("/enroll/monitor")
def enroll_monitor_frame(
    request: EnrollmentMonitorFrameRequest,
    payload: dict = Depends(require_auth),
):
    # Budget and processing slot are per heartbeat, inside (see there).
    with _enrollment_stage("monitor.request"):
        try:
            return _do_enrollment_monitor_frame(
                payload["phone"], request.session_id, request.frame
            )
        except sessions.SessionOwnershipError:
            raise HTTPException(status_code=403, detail="session_not_owned")


@app.get("/enroll/provisional-evidence")
def enroll_provisional_evidence(
    limit: int = Query(50, ge=1, le=100),
    payload: dict = Depends(require_auth),
):
    participant_id = _authenticated_member_id(payload["phone"])
    records = list_participant_evidence(
        provisional_evidence_collection, participant_id, limit=limit
    )
    return {"records": records}


@app.get("/enroll/reveal")
def enroll_reveal(session_id: str = Query(...), index: int = Query(...),
                   payload: dict = Depends(require_auth)):
    try:
        return _do_reveal(session_id, index, payload["phone"])
    except sessions.SessionOwnershipError:
        raise HTTPException(status_code=403, detail="session_not_owned")


@app.post("/enroll/skip-prompt")
def enroll_skip_prompt(request: SkipPromptRequest, payload: dict = Depends(require_auth)):
    """Development only (404 otherwise): the step counts as FAILED and the
    session can no longer complete an enrollment."""
    try:
        return _do_skip_prompt(request.session_id, request.prompt_index, payload["phone"])
    except sessions.SessionOwnershipError:
        raise HTTPException(status_code=403, detail="session_not_owned")


@app.post("/enroll/verify-prompt")
def enroll_verify_prompt(request: VerifyPromptRequest, payload: dict = Depends(require_auth)):
    received_ms = time.time() * 1000
    frame_count = len(request.frames) + len(request.monitor_frames)
    _consume_http_frame_budget(f"jwt:{payload['phone']}", frame_count)
    with _enrollment_stage(
        "verify_prompt.request",
        prompt_index=request.prompt_index,
        frame_count=frame_count,
    ):
        try:
            with _http_frame_processing_slot():
                return _do_verify_prompt(
                    payload["phone"], request.session_id, request.prompt_index,
                    request.frames, request.timestamps or [],
                    request.monitor_frames, request.monitor_timestamps,
                    request.reveal_shown_at, request.monotonic_timestamps,
                    request.frame_ids, request.frame_indices, request.attempt_number,
                    reveal_received_monotonic_ms=request.reveal_received_monotonic_ms,
                    received_ms=received_ms,
                )
        except sessions.SessionOwnershipError:
            raise HTTPException(status_code=403, detail="session_not_owned")


@app.get("/enroll/gaze-challenge")
def enroll_gaze_challenge(
                           dot_count: int = Query(
                               sessions.GAZE_ENROLL_DOT_COUNT,
                               ge=1,
                               le=len(sessions.GAZE_TARGET_POOL),
                           ),
                           enrollment_session_id: Optional[str] = Query(None),
                           payload: dict = Depends(require_auth)):
    if enrollment_session_id:
        enrollment_session = sessions.get_session(enrollment_session_id)
        if enrollment_session is None:
            raise HTTPException(status_code=404, detail="invalid_session")
        try:
            sessions.assert_owner(enrollment_session, payload["phone"])
        except sessions.SessionOwnershipError:
            raise HTTPException(status_code=403, detail="session_not_owned")
        consent = enrollment_session.get("enrollment_consent")
        if (
            not isinstance(consent, dict)
            or consent.get("version") != ENROLLMENT_CONSENT_VERSION
            or not isinstance(consent.get("consented_at"), datetime)
        ):
            raise HTTPException(
                status_code=403, detail="enrollment_consent_required"
            )

    _consume_new_gaze_session(payload["phone"], bool(enrollment_session_id))
    gaze_challenge = _do_gaze_challenge(payload["phone"], dot_count)
    if enrollment_session_id:
        enrollment_session["gaze_session_id"] = gaze_challenge["session_id"]
        gaze_session = sessions.get_session(gaze_challenge["session_id"])
        if gaze_session is not None:
            gaze_session["enrollment_session_id"] = enrollment_session_id
    return gaze_challenge


def gaze_calibration_available():
    """The calibration run exists only in development with vertical gaze in
    shadow mode (straight up/down pass unjudged there)."""
    return (
        APP_ENV == "development"
        and os.getenv("APP_ENV", "production").strip().lower() == "development"
        and cv_engine.GAZE_VERTICAL_MODE == "shadow"
    )


@app.get("/enroll/gaze-calibration")
def enroll_gaze_calibration(payload: dict = Depends(require_auth)):
    """Development only: a 32-dot calibration run (8 each of straight up,
    down, left and right, shuffled), revealed and verified with the normal
    /enroll/gaze-reveal and /enroll/gaze-verify. Every dot is shown once,
    passed or not, logged like a normal attempt with calibration=true, and
    the session can never be used to join a call."""
    if not gaze_calibration_available():
        raise HTTPException(status_code=404, detail="calibration_unavailable")
    session_id, session = sessions.create_gaze_session(
        phone=payload["phone"],
        calibration_targets=sessions.gaze_calibration_targets(),
    )
    counts = {}
    for target in session["calibration_targets"]:
        counts[target] = counts.get(target, 0) + 1
    sessions.GAZE_LOGGER.info(
        "GAZE_CALIBRATION_START session=%s dots=%d up=%d down=%d left=%d right=%d "
        "vertical_mode=%s calibration=true",
        sessions.gaze_session_tag(session_id), session["dot_count"],
        counts.get((0.0, -1.0), 0), counts.get((0.0, 1.0), 0),
        counts.get((-1.0, 0.0), 0), counts.get((1.0, 0.0), 0),
        cv_engine.GAZE_VERTICAL_MODE,
    )
    return {"session_id": session_id, "dot_count": session["dot_count"],
            "calibration": True}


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
                payload["phone"], target_shown_at=request.target_shown_at,
            )
    except sessions.SessionOwnershipError:
        raise HTTPException(status_code=403, detail="session_not_owned")


@app.post("/call/join-verify")
def call_join_verify(request: JoinVerifyRequest, payload: dict = Depends(require_auth)):
    _consume_http_frame_budget(f"jwt:{payload['phone']}", len(request.frames))
    try:
        with _http_frame_processing_slot():
            return _do_join_verify(
                payload["phone"],
                request.frames,
                request.gaze_session_id,
            )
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
        "score": None,
        "challenge_pending": (
            bool(call_session.get("challenge_prompt"))
            or call_session.get("occlusion_challenge") is not None
        ),
        "liveness_status": call_session.get(
            "last_liveness_challenge_status", "passed"
        ),
        "visual_deepfake_detection_status": "not_implemented",
        "revoked": bool(call_session.get("revoked")),
    }


async def _cleanup_empty_room_monitor(room_id):
    room = rooms.get_room(room_id)
    if room is None or not room["members"]:
        await livekit_monitoring.livekit_monitoring.stop_room(room_id)


def _join_room(call_session, room_id):
    member_id = _member_id(call_session)
    rooms.join_room(
        room_id,
        member_id,
        call_session["phone"],
        call_session["name"],
        identity_verification_status=call_session.get(
            "identity_verification_status", "unavailable"
        ),
        gaze_verification_status=call_session.get(
            "gaze_verification_status", "unavailable"
        ),
    )
    # The same dict, so liveness outcomes and the monitor's face re-check
    # land in one place. Never serialized: room snapshots and member
    # updates list their fields explicitly.
    rooms.get_room(room_id)["members"][member_id]["trust_evidence"] = (
        _trust_evidence(call_session)
    )
    return member_id


def _reset_liveness_schedule(call_session):
    _cancel_check(call_session)
    call_session["next_challenge_at"] = time.time() + _next_challenge_delay()
    call_session["last_liveness_challenge_status"] = "passed"


# Room lifecycle lines. Rooms live only in this process's memory, so a
# restart forgets every room: process_started / pid on each line show
# whether a room_not_found came from a different or restarted process.
ROOM_LOGGER = sessions.stderr_logger("deepshield.rooms")
PROCESS_STARTED_AT = datetime.now(timezone.utc)


def _log_room_event(event, room_id, member_id=None):
    # room_id may come straight from the URL: never let it forge log lines.
    safe_room = re.sub(r"[^A-Za-z0-9]", "?", str(room_id))[:16] or "-"
    ROOM_LOGGER.info(
        "ROOM_EVENT event=%s room=%s member=%s rooms_in_process=%d "
        "process_started=%s pid=%d",
        event, safe_room, member_id or "-", len(rooms.ROOMS),
        PROCESS_STARTED_AT.isoformat(timespec="seconds"), os.getpid(),
    )


@app.post("/call/rooms")
async def create_call_room(call_session: dict = Depends(require_call_token)):
    previous_room_id = call_session.get("room_id")
    room_id = rooms.create_room()
    member_id = _join_room(call_session, room_id)
    _log_room_event("create", room_id, member_id)
    call_session["room_id"] = room_id
    _reset_liveness_schedule(call_session)
    await _sync_check_state(call_session)
    if previous_room_id and previous_room_id != room_id:
        await livekit_monitoring.livekit_monitoring.remove_member(
            previous_room_id,
            member_id,
        )
        await _cleanup_empty_room_monitor(previous_room_id)
    return {"room_id": room_id}


@app.post("/call/rooms/{room_id}/join")
async def join_call_room(room_id: str, call_session: dict = Depends(require_call_token)):
    previous_room_id = call_session.get("room_id")
    try:
        member_id = _join_room(call_session, room_id)
    except rooms.RoomNotFoundError:
        _log_room_event("join_not_found", room_id, _member_id(call_session))
        raise HTTPException(status_code=404, detail="room_not_found")
    _log_room_event("join", room_id, member_id)
    call_session["room_id"] = room_id
    if previous_room_id != room_id:
        _reset_liveness_schedule(call_session)
    await _sync_check_state(call_session)
    if previous_room_id and previous_room_id != room_id:
        await livekit_monitoring.livekit_monitoring.remove_member(
            previous_room_id,
            member_id,
        )
        await _cleanup_empty_room_monitor(previous_room_id)
    return {"room_id": room_id, "members": rooms.snapshot(room_id)}


@app.post("/call/rooms/{room_id}/leave")
async def leave_call_room(room_id: str, call_session: dict = Depends(require_call_token)):
    """Idempotent: leaving an unknown room, or one you were never in, is a
    success. A client tearing down a call should never have to care which."""
    if call_session.get("room_id") == room_id:
        # A check in progress is cancelled, and the room told, while this
        # member is still in it.
        _cancel_check(call_session)
        await _sync_check_state(call_session)
    try:
        rooms.leave_room(room_id, _member_id(call_session))
    except rooms.RoomNotFoundError:
        pass
    await livekit_monitoring.livekit_monitoring.remove_member(
        room_id,
        _member_id(call_session),
    )
    await _cleanup_empty_room_monitor(room_id)
    if call_session.get("room_id") == room_id:
        call_session["room_id"] = None
        _cancel_check(call_session)
        call_session["next_challenge_at"] = None
    return {"ok": True}


@app.get("/call/rooms/{room_id}")
def get_call_room(room_id: str, call_session: dict = Depends(require_call_token)):
    room = rooms.get_room(room_id)
    if room is None:
        raise HTTPException(status_code=404, detail="room_not_found")
    if _member_id(call_session) not in room["members"]:
        raise HTTPException(status_code=403, detail="not_room_member")
    return {"room_id": room_id, "members": rooms.snapshot(room_id)}


@app.post("/call/rooms/{room_id}/livekit-token")
async def create_livekit_room_token(
    room_id: str,
    call_session: dict = Depends(require_call_token),
):
    room = rooms.get_room(room_id)
    if room is None:
        raise HTTPException(status_code=404, detail="room_not_found")

    member_id = _member_id(call_session)
    if (
        call_session.get("room_id") != room_id
        or member_id not in room["members"]
    ):
        raise HTTPException(status_code=403, detail="not_room_member")

    if not (
        settings.livekit_url
        and settings.livekit_api_key
        and settings.livekit_api_secret
    ):
        raise HTTPException(status_code=503, detail="livekit_not_configured")

    try:
        await livekit_monitoring.livekit_monitoring.ensure_room_started(room_id)
    except livekit_monitoring.LiveKitMonitoringUnavailable as exc:
        raise HTTPException(
            status_code=503,
            detail="server_side_media_monitor_unavailable",
        ) from exc

    member = room["members"][member_id]
    token = (
        livekit_api.AccessToken(
            settings.livekit_api_key,
            settings.livekit_api_secret,
        )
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


# ════════════════════════════════════════════════════════════════════════════
# WebSockets
# ════════════════════════════════════════════════════════════════════════════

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
        "identity_verification_status": member[
            "identity_verification_status"
        ],
        "gaze_verification_status": member["gaze_verification_status"],
        "state": member["state"],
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
    state_changed = member["state"] != state
    member["state"] = state
    member["last_seen"] = time.time()
    room["last_activity"] = member["last_seen"]
    if state_changed:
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
    """Clear the facial prompt in progress (the check itself is separate)."""
    call_session["challenge_prompt"] = None
    call_session["challenge_started_at"] = None


def _cancel_check(call_session):
    """Abandon the check in progress (left the room, moved rooms): no outcome
    is recorded and the room hears "cancelled"."""
    _clear_challenge(call_session)
    call_session["occlusion_challenge"] = None
    call_session["check"] = None
    call_session["retry_due"] = False


# ── Checks in progress (docs/ws-protocol.md, "Checks in progress") ─────────
# A check is one liveness check of up to CHECK_MAX_ATTEMPTS attempts, each a
# facial `challenge` or an `occlusion_challenge` (one kind per check). It
# lives in call_session["check"] from the first attempt's issue until the
# final outcome; _sync_check_state() mirrors it onto the room member
# (rooms.start_check / end_check), where the LiveKit monitor reads it.
# Nothing about a check is sent to the other members: they see only the held
# video frame, like a brief network stall (no check_started / check_ended
# messages, no check fields in room_snapshot or monitoring entries). The
# participant being checked has the challenge messages (which carry check_id
# and attempt) and the results. The prompt is never shared.
CHECK_KIND_LIVENESS = "liveness"
CHECK_KIND_OCCLUSION = "occlusion"
CHECK_OUTCOMES = ("passed", "failed", "insufficient", "timed_out", "cancelled")
CHECK_RETRY = "retry"


def _active_check(call_session):
    """The check this call session has in progress, or None. Between two
    attempts it is still in progress (the second is issued at once)."""
    check = call_session.get("check")
    if not isinstance(check, dict) or not check.get("attempt"):
        return None
    return {
        "check_id": check["check_id"],
        "kind": check["kind"],
        "attempt": check["attempt"],
        "started_at": check["started_at"],
        "deadline_at": check["deadline_at"],
    }


def _resolve_check_attempt(call_session, outcome):
    """Settle the attempt that just ended ("passed", "failed",
    "insufficient" or "timed_out").

    A pass ends the check. Anything else before the last attempt returns
    CHECK_RETRY and marks the next attempt due (the monitor loop issues it
    at once, with a different prompt); nothing is recorded. On the last
    attempt the outcome is final: a failure or timeout records a failed
    liveness outcome (badge red until a later check passes), "insufficient"
    records nothing. A session without a check record (built directly) is
    treated as being on its last attempt. Returns the final outcome or
    CHECK_RETRY. Never revokes the call."""
    check = call_session.get("check")
    attempt = check["attempt"] if isinstance(check, dict) else CHECK_MAX_ATTEMPTS
    if outcome != "passed" and attempt < CHECK_MAX_ATTEMPTS:
        call_session["retry_due"] = True
        call_session["last_liveness_challenge_status"] = "pending"
        return CHECK_RETRY
    if outcome == "passed":
        _record_liveness_outcome(call_session, True)
        call_session["last_liveness_challenge_status"] = "passed"
    elif outcome in ("failed", "timed_out"):
        _record_liveness_outcome(call_session, False)
        call_session["last_liveness_challenge_status"] = "failed"
    else:
        # Not a failure, but nothing verified it either: unverified (YELLOW)
        # until a later check passes. The hold ends as for any final outcome.
        _trust_evidence(call_session)["liveness_inconclusive"] = True
        call_session["last_liveness_challenge_status"] = "insufficient"
    call_session["last_check_outcome"] = (
        check["check_id"] if isinstance(check, dict) else None, outcome,
    )
    call_session["check"] = None
    call_session["retry_due"] = False
    call_session["next_challenge_at"] = time.time() + _next_challenge_delay()
    return outcome


async def _sync_check_state(call_session):
    """Mirror the call session's check onto its room member (server-side
    only: nothing is sent to the rest of the room) and log a start, a
    second attempt or an end. Idempotent."""
    room_id, room, member = _own_member(call_session)
    if member is None:
        return
    active = _active_check(call_session)
    current = member.get("check_id") if member.get("check_in_progress") else None
    if (
        active is not None
        and current == active["check_id"]
        and member.get("check_attempt") == active["attempt"]
    ):
        return
    if current is not None and (active is None or current != active["check_id"]):
        ended = rooms.end_check(member)
        outcome_id, outcome = call_session.get("last_check_outcome") or (None, None)
        outcome = outcome if outcome_id == current and outcome in CHECK_OUTCOMES else "cancelled"
        logger.info(
            "CHECK_ENDED room=%s member=%s check=%s kind=%s outcome=%s",
            room_id, member["member_id"], current, ended["check_kind"], outcome,
        )
    if active is not None:
        rooms.start_check(
            member, active["check_id"], active["kind"],
            active["started_at"], active["deadline_at"], attempt=active["attempt"],
        )
        logger.info(
            "CHECK_STARTED room=%s member=%s check=%s kind=%s attempt=%d",
            room_id, member["member_id"], active["check_id"], active["kind"],
            active["attempt"],
        )
    # The monitor holds or releases this participant's result at once.
    await _refresh_trust_dashboard(call_session)


def _expire_stale_challenge(call_session):
    """Settle, as timed out, a facial attempt whose deadline has passed (also
    one that lapsed while the monitor socket was away). Returns None when
    nothing expired, else _resolve_check_attempt()'s result."""
    started_at = call_session.get("challenge_started_at")
    if started_at is None or time.time() - started_at < CHALLENGE_TIMEOUT_SECONDS:
        return None
    _clear_challenge(call_session)
    return _resolve_check_attempt(call_session, "timed_out")


def _challenge_due(call_session):
    """Challenges run on a valid room session, independently of detector
    state. A second attempt is due at once."""
    if (
        call_session.get("revoked")
        or call_session.get("challenge_prompt") is not None
        or call_session.get("occlusion_challenge") is not None
    ):
        return False
    room_id, room, member = _own_member(call_session)
    if room_id is None or room is None or member is None:
        return False
    if call_session.get("retry_due") and call_session.get("check") is not None:
        return True
    next_challenge_at = call_session.get("next_challenge_at")
    if next_challenge_at is None:
        next_challenge_at = time.time() + _next_challenge_delay()
        call_session["next_challenge_at"] = next_challenge_at
    return time.time() >= next_challenge_at


def _liveness_status_message(call_session, liveness_status, reason=None):
    message = {
        "type": "status",
        "state": _call_tracker(call_session).state,
        "score": None,
        "signals": None,
        "liveness_status": liveness_status,
        "visual_deepfake_detection_status": "not_implemented",
    }
    if reason is not None:
        message["liveness_reason"] = reason
    return message


@app.websocket("/call/monitor")
async def call_monitor(websocket: WebSocket, token: str = Query(...)):
    """Deliver trusted worker summaries and authenticated liveness controls."""
    call_session = get_call_session(token)
    if call_session is None:
        revoked = get_call_session(token, include_revoked=True)
        await websocket.close(code=4403 if revoked else 4401)
        return

    await websocket.accept()
    rate_principal = f"call:{_member_id(call_session)}"
    tracker = _call_tracker(call_session)
    expired_liveness_challenge = _expire_stale_challenge(call_session)
    expired_occlusion_result = _expire_stale_occlusion_challenge(call_session)
    room_id = call_session.get("room_id")

    if room_id:
        room = rooms.get_room(room_id)
        member = room["members"].get(_member_id(call_session)) if room else None
        if member is not None:
            member["ws"] = websocket
            member["state"] = tracker.state
            member["last_seen"] = time.time()
            room["last_activity"] = member["last_seen"]
            await websocket.send_json({
                "type": "room_snapshot",
                "room_id": room_id,
                "self_member_id": member["member_id"],
                "members": rooms.snapshot(room_id),
            })
            await websocket.send_json({
                "type": "monitoring_snapshot",
                "room_id": room_id,
                "participants": livekit_monitoring.livekit_monitoring.snapshot(
                    room_id
                ),
            })
            await rooms.broadcast(room_id, _member_update_message(member),
                                  exclude_member_id=member["member_id"])

    # A facial attempt that lapsed while away was settled above: a second
    # attempt (if any) is issued by the loop below; a final failure is in
    # this status. Nothing revokes the call.
    await websocket.send_json(_liveness_status_message(
        call_session,
        call_session.get("last_liveness_challenge_status", "passed"),
        reason=(
            "challenge_timeout"
            if expired_liveness_challenge == "timed_out" else None
        ),
    ))
    if call_session.get("challenge_prompt"):
        check = call_session.get("check") or {}
        await websocket.send_json(challenge_message(
            call_session["challenge_prompt"],
            started_at=call_session.get("challenge_started_at"),
            check_id=check.get("check_id"),
            attempt=check.get("attempt", 1),
        ))
    elif call_session.get("occlusion_challenge") is not None:
        challenge = call_session["occlusion_challenge"]
        await websocket.send_json(
            occlusion_challenge_message(
                challenge,
                started_at=challenge["started_at"],
            )
        )
    if expired_occlusion_result is not None:
        await websocket.send_json(expired_occlusion_result)

    try:
        while True:
            # Every path below that starts, resolves or expires a challenge
            # comes back here, so the room's view of the check follows it.
            await _sync_check_state(call_session)
            if _challenge_due(call_session):
                await websocket.send_json(_issue_live_challenge(call_session))
                continue

            receive_timeout = None
            if call_session.get("challenge_started_at") is not None:
                receive_timeout = CHALLENGE_TIMEOUT_SECONDS - (
                    time.time() - call_session["challenge_started_at"]
                )
            occlusion_challenge = call_session.get("occlusion_challenge")
            if occlusion_challenge is not None:
                occlusion_timeout = CHALLENGE_TIMEOUT_SECONDS - (
                    time.time() - occlusion_challenge["started_at"]
                )
                receive_timeout = (
                    occlusion_timeout
                    if receive_timeout is None
                    else min(receive_timeout, occlusion_timeout)
                )
            elif call_session.get("challenge_started_at") is None:
                current_room_id, _, current_member = _own_member(call_session)
                if current_room_id is not None and current_member is not None:
                    receive_timeout = max(
                        0.0,
                        call_session["next_challenge_at"] - time.time(),
                    )

            try:
                if receive_timeout is not None and receive_timeout <= 0:
                    raise asyncio.TimeoutError
                if receive_timeout is None:
                    msg = await _receive_ws_json(websocket, rate_principal)
                else:
                    msg = await asyncio.wait_for(
                        _receive_ws_json(websocket, rate_principal),
                        timeout=receive_timeout,
                    )
            except asyncio.TimeoutError:
                occlusion_challenge = call_session.get("occlusion_challenge")
                if (
                    occlusion_challenge is not None
                    and time.time() - occlusion_challenge["started_at"]
                    >= CHALLENGE_TIMEOUT_SECONDS
                ):
                    result = _finish_occlusion_challenge(call_session, timed_out=True)
                    await _update_room_member(
                        call_session,
                        websocket,
                        tracker.state,
                    )
                    await websocket.send_json(result)
                    await _refresh_trust_dashboard(call_session)
                elif call_session.get("challenge_started_at") is not None:
                    resolution = _expire_stale_challenge(call_session)
                    if resolution not in (None, CHECK_RETRY):
                        await _update_room_member(call_session, websocket, tracker.state)
                        await websocket.send_json(_liveness_status_message(
                            call_session, "failed", reason="challenge_timeout",
                        ))
                        await _refresh_trust_dashboard(call_session)
                continue

            if msg is None:
                continue
            mtype = msg.get("type")

            if mtype == "frame":
                await websocket.send_json({
                    "type": "error",
                    "detail": "client_frames_not_authoritative",
                })

            elif mtype == "occlusion_frame":
                current_session = get_call_session(token)
                if current_session is not call_session:
                    revoked = get_call_session(token, include_revoked=True)
                    await websocket.close(code=4403 if revoked else 4401)
                    return

                try:
                    frame = await run_bounded_frame_work(
                        _decode_frame,
                        msg["frame"],
                    )
                except FrameProcessingBusy:
                    await websocket.send_json({
                        "type": "error",
                        "detail": "frame_processing_busy",
                    })
                    continue
                if frame is None:
                    await websocket.send_json({
                        "type": "error",
                        "detail": "invalid_frame",
                    })
                    continue
                challenge, metadata_error = _occlusion_frame_metadata(
                    call_session,
                    msg,
                    frame,
                )
                if challenge is None:
                    detail = (
                        "challenge_replayed"
                        if msg.get("challenge_id")
                        in call_session.get("completed_occlusion_challenge_ids", [])
                        else "stale_or_unknown_challenge"
                    )
                    await websocket.send_json({"type": "error", "detail": detail})
                    continue
                if metadata_error is not None:
                    progress = challenge["evaluator"].process_frame(
                        None,
                        None,
                        quality_ok=False,
                    )
                else:
                    try:
                        face_landmarks, hands_landmarks, quality_ok = (
                            await run_bounded_frame_work(
                                _extract_occlusion_signals,
                                frame,
                            )
                        )
                    except FrameProcessingBusy:
                        # Not judged: counted for OCCLUSION_ATTEMPT.
                        challenge["busy_frames"] = challenge.get("busy_frames", 0) + 1
                        await websocket.send_json({
                            "type": "error",
                            "detail": "frame_processing_busy",
                        })
                        continue
                    progress = challenge["evaluator"].process_frame(
                        face_landmarks,
                        hands_landmarks,
                        quality_ok=quality_ok,
                    )
                await websocket.send_json({
                    "type": "occlusion_progress",
                    "challenge_id": challenge["challenge_id"],
                    "status": progress["status"],
                    "reason_code": (
                        metadata_error or progress["reason_code"]
                    ),
                })

            elif mtype == "occlusion_finish":
                challenge = call_session.get("occlusion_challenge")
                if challenge is None or msg.get("challenge_id") != challenge["challenge_id"]:
                    detail = (
                        "challenge_replayed"
                        if msg.get("challenge_id")
                        in call_session.get("completed_occlusion_challenge_ids", [])
                        else "stale_or_unknown_challenge"
                    )
                    await websocket.send_json({"type": "error", "detail": detail})
                    continue
                result = _finish_occlusion_challenge(call_session)
                await _update_room_member(
                    call_session,
                    websocket,
                    tracker.state,
                )
                await websocket.send_json(result)
                await _refresh_trust_dashboard(call_session)

            elif mtype == "challenge_response":
                if call_session.get("occlusion_challenge") is not None:
                    await websocket.send_json({
                        "type": "error",
                        "detail": "occlusion_challenge_pending",
                    })
                    continue
                active_challenge_prompt = call_session.get("challenge_prompt")
                if active_challenge_prompt is None:
                    await websocket.send_json({
                        "type": "error",
                        "detail": "no_active_challenge",
                    })
                    continue
                asserted = msg.get("passed")

                # The client assertion is honored only in explicit debug mode.
                if asserted is not None and _debug_metrics_enabled():
                    logger.warning("challenge_response.passed honoured (debug)")
                    passed = bool(asserted)
                else:
                    # Evaluate the supplied frames against the active challenge
                    # via cv_engine (real, Section 2). No frames, no pass.
                    response_frames = msg.get("frames") or []
                    try:
                        landmarks_seq = await run_bounded_frame_work(
                            _process_challenge_response_images,
                            response_frames,
                        )
                    except FrameProcessingBusy:
                        await websocket.send_json({
                            "type": "error",
                            "detail": "frame_processing_busy",
                        })
                        continue
                    if landmarks_seq is None:
                        await websocket.send_json({
                            "type": "error",
                            "detail": "invalid_frame",
                        })
                        continue

                    passed = bool(active_challenge_prompt) and cv_engine.validate_prompt(
                        active_challenge_prompt, landmarks_seq
                    )

                _clear_challenge(call_session)
                resolution = _resolve_check_attempt(
                    call_session, "passed" if passed else "failed",
                )
                if resolution == CHECK_RETRY:
                    # The loop issues the second attempt (another prompt) now.
                    continue
                # Final: passed, or failed (badge red until a later check
                # passes). The call goes on either way.
                await _update_room_member(call_session, websocket, tracker.state)
                await _refresh_trust_dashboard(call_session)
                await websocket.send_json(_liveness_status_message(
                    call_session,
                    "passed" if passed else "failed",
                    reason=None if passed else "challenge_failed",
                ))

            else:
                await websocket.send_json({"type": "error", "detail": "unknown_message_type"})

    except WebSocketDisconnect:
        pass
    except Exception:
        logger.exception("Monitor WebSocket failed.")
    finally:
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
        await websocket.close(code=4403 if revoked else 4401)
        return

    room_id = call_session.get("room_id")
    if not room_id:
        # Signalling is meaningless without a room to signal inside: the
        # caller must POST /call/rooms or /call/rooms/{id}/join first.
        await websocket.close(code=4409)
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
        logger.exception("Signaling WebSocket failed.")
    finally:
        if entry in peers:
            peers.remove(entry)
