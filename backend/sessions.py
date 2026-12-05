"""Enrollment session management.

Module-level SESSIONS dict keyed by session_id (uuid4 hex), created by
GET /enroll/challenge.
Sessions expire after SESSION_TIMEOUT_SECONDS.

This module owns:
  - the prompt catalogue and late-reveal (directional prompts resolved
    server-side, never trusting a client-sent direction)
  - continuity checks (temporal gaps / consecutive no-face in monitor frames)
  - identity-consistency checks (max pairwise distance across stored
    encodings from ml_signals.compute_encoding)

It does not know about MediaPipe/face_recognition/HTTP — callers (api/main.py)
decode frames and call cv_engine/ml_signals, then hand this module plain
landmarks-present flags, timestamps, and encodings.
"""
import logging
import math
import os
import random
import threading
import time
from uuid import uuid4

from validators.behavioralFeatures import BehavioralFeatureExtractor
from validators.liveBehavioralAccumulator import LiveBehavioralAccumulator
from validators.thresholds import THRESHOLDS
from gaze_config import GAZE_VERTICAL_MODE

SESSION_TIMEOUT_SECONDS = 600


def _positive_float_env(name, default):
    try:
        value = float(os.getenv(name, str(default)))
    except ValueError:
        raise RuntimeError(f"{name} must be a number") from None
    if not math.isfinite(value) or value <= 0:
        raise RuntimeError(f"{name} must be a positive number")
    return value


def _positive_int_env(name, default):
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        raise RuntimeError(f"{name} must be an integer") from None
    if value < 1:
        raise RuntimeError(f"{name} must be a positive integer")
    return value


# ── Action-prompt timing and retries (enrollment liveness steps) ────────────
# Per step: the client shows a "Get ready" countdown that reveals nothing,
# then asks the server to reveal the action, starts capturing at once, and
# must submit within the response window (plus a network grace) of the
# server's reveal time.
ACTION_COUNTDOWN_SECONDS = 3
ACTION_RESPONSE_WINDOW_MS = _positive_float_env("ACTION_RESPONSE_WINDOW_MS", 4000)
ACTION_NETWORK_GRACE_MS = _positive_float_env("ACTION_NETWORK_GRACE_MS", 1500)
# Frame capture times may stray this far either side of [reveal, reveal +
# window] (client clock jitter, the frame being captured on the next tick).
ACTION_CAPTURE_TOLERANCE_MS = 250
# A heartbeat gap is excused only while a step submission is in flight, and
# for at most (response window + network grace), never more than this.
ACTION_SUBMISSION_GAP_CAP_MS = 10000.0
# Gaze challenge attempts (reveal + verify) are logged one line each. The
# server has no logging config, so without its own handler logger.info is
# dropped under uvicorn; give this logger one so every attempt reaches stderr.
def stderr_logger(name):
    """A logger that writes INFO+ to stderr with a timestamp, so its lines
    reach the console and a teed server.log under uvicorn's default config
    (which leaves application loggers without a handler)."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


GAZE_LOGGER = stderr_logger("deepshield.gaze")
# Enrollment monitor heartbeats, per-step face sampling, continuity breaks.
ENROLL_LOGGER = stderr_logger("deepshield.enrollment")

# Action-prompt reveals and attempts, one line each (same reason as above).
ACTION_LOGGER = stderr_logger("deepshield.liveness_action")
# A heartbeat gap longer than this, or this many heartbeats in a row
# without a face, is a continuity break. A break fails only the step in
# progress (it is retried with a new action, completed steps are kept); the
# session ends only once the cumulative no-face + gap time passes
# ENROLLMENT_CONTINUITY_MAX_GAP_SECONDS.
CONTINUITY_GAP_MS = 4000
CONTINUITY_MAX_CONSECUTIVE_NO_FACE = 5
# This many heartbeats in a row with a counted second face (one at least
# ENROLLMENT_SECOND_FACE_MIN_AREA_RATIO of the primary, see main.py) are a
# continuity break too: the step in progress fails and is retried, the
# session goes on. One such heartbeat alone is tolerated as a false
# detection. Between steps nothing fails, but the client is told.
CONTINUITY_MAX_CONSECUTIVE_MULTIPLE_FACES = _positive_int_env(
    "CONTINUITY_MAX_CONSECUTIVE_MULTIPLE_FACES", 2,
)
ENROLLMENT_CONTINUITY_MAX_GAP_SECONDS = _positive_float_env(
    "ENROLLMENT_CONTINUITY_MAX_GAP_SECONDS", 15,
)
# Step detail of an attempt failed by a continuity break.
CONTINUITY_STEP_DETAIL = "continuity_lost"
# dead_reason of an enrollment session whose continuity broke for good.
CONTINUITY_DEAD_REASON = "continuity_broken"
# Euclidean distance between 128-D dlib face encodings below which two faces
# count as the same person (enrollment steps, gaze steps, monitor samples).
# 0.6 is face_recognition's default, kept until calibration says otherwise
# (docs/metrics/face_threshold_calibration.md). JOIN_FACE_MATCH_THRESHOLD
# (api/main.py) defaults to this value.
IDENTITY_MAX_DISTANCE = _positive_float_env("FACE_MATCH_THRESHOLD", 0.6)
FACE_MATCH_TEST_MODE = os.getenv("FACE_MATCH_TEST_MODE", "false").strip().lower() in {
    "1", "true", "yes", "on",
}
FACE_MATCH_TEST_MIN_DISTANCE = 0.8
if FACE_MATCH_TEST_MODE:
    if os.getenv("APP_ENV", "").strip().lower() != "development":
        raise RuntimeError(
            "FACE_MATCH_TEST_MODE is only allowed when APP_ENV=development"
        )
    IDENTITY_MAX_DISTANCE = max(IDENTITY_MAX_DISTANCE, FACE_MATCH_TEST_MIN_DISTANCE)
    logging.getLogger("deepshield.face_match").warning(
        "FACE_MATCH_TEST_MODE is enabled: face-match cutoff is relaxed; "
        "do not use this mode with real users"
    )
# A face mismatch fails the step; this many mismatched steps in a row
# (no matched step in between) end the session.
ENROLLMENT_MAX_CONSECUTIVE_FACE_MISMATCHES = 3
# Head-turn / nod actions: MediaPipe may lose the face at extreme yaw or
# pitch. Up to this long a face loss inside the action's response window is
# excused (step frames and heartbeats); identity before vs after the loss is
# still checked. Heartbeats arrive about once a second.
HEAD_MOVE_FACE_LOSS_MAX_MS = _positive_float_env("HEAD_MOVE_FACE_LOSS_MAX_MS", 1000)
HEAD_MOVE_MONITOR_NO_FACE_ALLOWANCE = max(1, int(HEAD_MOVE_FACE_LOSS_MAX_MS // 1000))


def is_head_movement_prompt(prompt_key):
    """Actions that turn or nod the head (any part of a compound action)."""
    tokens = str(prompt_key or "").split("_")
    return "turn" in tokens or "nod" in tokens

PROMPTS = [
    # Sequential
    "blink_smile", "blink_turn_left", "blink_turn_right", "blink_nod",
    "smile_turn_left", "smile_turn_right", "smile_nod",
    "nod_turn_left", "nod_turn_right",
    "raise_eyebrows_left", "raise_eyebrows_right",
    "raise_eyebrows_smile", "raise_eyebrows_nod", "raise_eyebrows_blink",
    "open_mouth_blink", "open_mouth_smile",
    "open_mouth_turn_left", "open_mouth_turn_right", "open_mouth_nod",
    # Simultaneous
    "nod_smile_together", "blink_smile_together",
    "raise_eyebrows_smile_together", "nod_open_mouth_together",
    "blink_open_mouth_together", "raise_eyebrows_open_mouth_together",
    "blink_raise_eyebrows_together",
    # Time-based
    "smile_hold_2sec", "blink_hold_3sec", "move_closer",
    "continuous_blink_5sec", "slow_smile",
]
ENROLLMENT_PROMPTS = [*PROMPTS, "occlusion"]
ENROLLMENT_OCCLUSION_REQUIRED_MS = _positive_float_env(
    "ENROLLMENT_OCCLUSION_REQUIRED_MS", 3000,
)

TIME_BASED_PROMPTS = {
    "smile_hold_2sec", "blink_hold_3sec", "move_closer",
    "continuous_blink_5sec", "slow_smile",
}

SIMULTANEOUS_PROMPTS = {
    "nod_smile_together", "blink_smile_together",
    "raise_eyebrows_smile_together", "nod_open_mouth_together",
    "blink_open_mouth_together", "raise_eyebrows_open_mouth_together",
    "blink_raise_eyebrows_together",
}

# session_id (uuid4 hex) -> session dict
SESSIONS = {}
_GAZE_SESSION_CLAIM_LOCK = threading.Lock()


class SessionOwnershipError(Exception):
    pass


def evict_expired_sessions():
    with _GAZE_SESSION_CLAIM_LOCK:
        now = time.time()
        expired_ids = [
            session_id for session_id, session in SESSIONS.items()
            if now - session["created"] > SESSION_TIMEOUT_SECONDS
        ]
        for session_id in expired_ids:
            del SESSIONS[session_id]


def assert_owner(session, phone):
    if session["phone"] != phone:
        raise SessionOwnershipError()


def is_directional(prompt_key):
    """Check if a prompt contains turn_left or turn_right."""
    return "turn_left" in prompt_key or "turn_right" in prompt_key


def make_unresolved(prompt_key):
    """Convert e.g. 'blink_turn_left' -> 'blink_turn'."""
    return prompt_key.replace("_left", "").replace("_right", "")


def resolve_direction(unresolved_key, param):
    """Resolve e.g. 'blink_turn' + 'left' -> 'blink_turn_left'."""
    if param in ("left", "right"):
        return unresolved_key + "_" + param
    return unresolved_key


def _parse_demo_actions(raw):
    """DEEPSHIELD_DEMO_ACTIONS: comma-separated expression/movement action
    keys that the rotating action picks (enrollment first prompt and retry,
    in-call liveness challenge and retry) are limited to. A directional key
    may be given with or without its side (raise_eyebrows /
    raise_eyebrows_left). Occlusion is not an allowlist action: it is always
    on in-call and not used in enrollment while the allowlist is set, so
    listing it is an error. Unset or empty: None, every action stays in
    rotation."""
    names = [name.strip() for name in str(raw or "").split(",") if name.strip()]
    if not names:
        return None
    if "occlusion" in names:
        raise RuntimeError(
            "DEEPSHIELD_DEMO_ACTIONS must not list 'occlusion': occlusion is "
            "always on in-call (every third check) and is not used in "
            "enrollment while the allowlist is set"
        )
    allowed, unknown = [], []
    for name in names:
        matches = [
            prompt for prompt in PROMPTS
            if prompt == name or make_unresolved(prompt) == name
        ]
        if not matches:
            unknown.append(name)
        allowed.extend(prompt for prompt in matches if prompt not in allowed)
    if unknown:
        raise RuntimeError(
            f"DEEPSHIELD_DEMO_ACTIONS has unknown action(s): {', '.join(unknown)}"
        )
    if len({make_unresolved(prompt) for prompt in allowed}) < 2:
        raise RuntimeError(
            "DEEPSHIELD_DEMO_ACTIONS needs at least 2 different actions so a "
            "retry can pick a different one"
        )
    return allowed


DEMO_ACTIONS = _parse_demo_actions(os.getenv("DEEPSHIELD_DEMO_ACTIONS"))
if DEMO_ACTIONS:
    ACTION_LOGGER.info("DEMO_ACTIONS active: %s", DEMO_ACTIONS)
else:
    ACTION_LOGGER.info("DEMO_ACTIONS unset: full pool")


def enrollment_prompt_pool():
    """The actions an enrollment retry may draw: DEMO_ACTIONS (never
    occlusion) when set, else the full enrollment rotation."""
    return list(DEMO_ACTIONS) if DEMO_ACTIONS else ENROLLMENT_PROMPTS


def _initial_enrollment_prompts(prompt_count):
    """Unset DEMO_ACTIONS: a draw from the full enrollment rotation
    (occlusion included). Set: every step from the allowlist only, so
    enrollment never asks for occlusion; distinct actions while the
    allowlist has enough."""
    if not DEMO_ACTIONS:
        return random.sample(ENROLLMENT_PROMPTS, prompt_count)
    by_base = {}
    for prompt in DEMO_ACTIONS:
        by_base.setdefault(make_unresolved(prompt), []).append(prompt)
    bases = list(by_base)
    picked = (
        random.sample(bases, prompt_count) if len(bases) >= prompt_count
        else [random.choice(bases) for _ in range(prompt_count)]
    )
    return [random.choice(by_base[base]) for base in picked]


def is_expired(session):
    return time.time() - session["created"] > SESSION_TIMEOUT_SECONDS


def create_session(phone=None, prompt_count=3):
    """Create a new enrollment session, returns (session_id, session)."""
    evict_expired_sessions()
    selected = _initial_enrollment_prompts(prompt_count)
    session_id = uuid4().hex

    session = {
        "session_id": session_id,
        "phone": phone,
        "prompts": selected,
        "created": time.time(),
        "monitor_encodings": [],
        "candidate_encodings": [None] * prompt_count,
        "behavioral_observations": [],
        "behavioral_attempts": {},
        "behavioral_seen_frame_ids": set(),
        "behavioral_seen_frame_hashes": set(),
        "behavioral_lock": threading.RLock(),
        "prompt_results": [],
        "prompt_results_by_index": [None] * prompt_count,
        "reveal_params": [None] * prompt_count,
        # Action-prompt attempt state, per step (see reveal()).
        "action_attempts": [0] * prompt_count,
        "action_awaiting_verify": [False] * prompt_count,
        "action_revealed_at": [None] * prompt_count,
        "action_window_ms": [None] * prompt_count,
        # Server time a step submission started processing, and how long
        # that in-flight submission may excuse a heartbeat gap (None: idle).
        "action_verify_started_ms": None,
        "action_verify_gap_cap_ms": None,
        "action_verify_index": None,
        # Per step: why the current attempt lost continuity (None: it did
        # not). Such an attempt can never pass.
        "step_continuity_lost": [None] * prompt_count,
        # Cumulative time without a face / in unexcused heartbeat gaps.
        "continuity_no_face_ms": 0.0,
        "continuity_gap_ms": 0.0,
        "consecutive_face_mismatches": 0,
        "action_history": [[] for _ in range(prompt_count)],
        "action_passed": [False] * prompt_count,
        "dead_reason": None,
        # Set when a step was skipped (development only): such a session
        # can never commit an enrollment, full or partial.
        "commit_blocked": None,
        "last_monitor_ts": None,
        "monitor_consecutive_no_face": 0,
        # Response windows of revealed occlusion / head-turn / nod actions:
        # only inside one may a heartbeat without a face be excused.
        "face_loss_windows": [],
        "continuity_broken": False,
        "identity_inconsistent": False,
        "profile_committed": False,
    }
    with _GAZE_SESSION_CLAIM_LOCK:
        SESSIONS[session_id] = session
    return session_id, session


def begin_behavioral_attempt(session, session_id, prompt_index, attempt_number=None):
    """Return a feature tracker and metrics scoped to one prompt attempt."""
    with session["behavioral_lock"]:
        attempts = session.setdefault("behavioral_attempts", {})
        if any(
            index == prompt_index and not attempt.get("closed")
            for (index, _number), attempt in attempts.items()
        ):
            raise ValueError("attempt_in_progress")
        existing_numbers = [
            number for index, number in attempts if index == prompt_index
        ]
        latest_number = max(existing_numbers, default=0)

        if attempt_number is None:
            attempt_number = latest_number + 1
        if type(attempt_number) is not int or attempt_number < 1:
            raise ValueError("invalid_attempt_number")

        key = (prompt_index, attempt_number)
        if key in attempts:
            raise ValueError("duplicate_attempt")
        if attempt_number <= latest_number:
            raise ValueError("invalid_attempt_number")

        attempt = {
            "session_id": session_id,
            "prompt_index": prompt_index,
            "prompt_id": session["prompts"][prompt_index],
            "attempt_number": attempt_number,
            "extractor": BehavioralFeatureExtractor(),
            "observations": [],
            "total_received_frames": 0,
            "valid_frames": 0,
            "invalid_frames": 0,
            "duplicate_frames": 0,
            "observation_duration_ms": 0.0,
            "completed_blink_cycles": 0,
            "frame_quality_rejection_reasons": {},
            "last_valid_timestamp_ms": None,
            "closed": False,
        }
        attempts[key] = attempt
        return attempt


def next_behavioral_attempt_number(session, prompt_index):
    with session["behavioral_lock"]:
        attempts = session.get("behavioral_attempts", {})
        existing_numbers = [
            number for index, number in attempts if index == prompt_index
        ]
        return max(existing_numbers, default=0) + 1


def record_behavioral_frame(
    session,
    attempt,
    frame_id,
    frame_sequence_index,
    frame_hash,
    landmarks,
    monotonic_timestamp_ms,
):
    """Record one frame under the session-local behavioral lock."""
    with session["behavioral_lock"]:
        attempt["total_received_frames"] += 1
        seen_frame_ids = session["behavioral_seen_frame_ids"]
        seen_frame_hashes = session["behavioral_seen_frame_hashes"]

        duplicate_reason = None
        if frame_id in seen_frame_ids:
            duplicate_reason = "duplicate_frame_id"
        elif frame_hash is not None and frame_hash in seen_frame_hashes:
            duplicate_reason = "duplicate_frame_content"

        if duplicate_reason is not None:
            seen_frame_ids.add(frame_id)
            attempt["duplicate_frames"] += 1
            features = BehavioralFeatureExtractor._empty_observation(
                monotonic_timestamp_ms,
                {"valid": False, "reasons": (duplicate_reason,)},
            )
            frame_quality_status = "duplicate"
        elif attempt["closed"]:
            attempt["invalid_frames"] += 1
            attempt["last_valid_timestamp_ms"] = None
            features = BehavioralFeatureExtractor._empty_observation(
                monotonic_timestamp_ms,
                {"valid": False, "reasons": ("attempt_closed",)},
            )
            frame_quality_status = "invalid"
        else:
            seen_frame_ids.add(frame_id)
            if frame_hash is not None:
                seen_frame_hashes.add(frame_hash)

            features = attempt["extractor"].process(
                landmarks, monotonic_timestamp_ms
            )
            quality = features["quality"]
            if quality["valid"]:
                attempt["valid_frames"] += 1
                timestamp = features["timestamp_ms"]
                previous_timestamp = attempt["last_valid_timestamp_ms"]
                if previous_timestamp is not None:
                    delta = timestamp - previous_timestamp
                    if 0 < delta <= attempt["extractor"].max_frame_gap_ms:
                        attempt["observation_duration_ms"] += delta
                attempt["last_valid_timestamp_ms"] = timestamp
                if features["blink_event"] is not None:
                    attempt["completed_blink_cycles"] += 1
                frame_quality_status = "valid"
            else:
                attempt["invalid_frames"] += 1
                attempt["last_valid_timestamp_ms"] = None
                frame_quality_status = "invalid"

        quality = features["quality"]
        rejection_reasons = attempt["frame_quality_rejection_reasons"]
        if not quality["valid"]:
            for reason in quality["reasons"]:
                rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1

        try:
            timestamp = float(monotonic_timestamp_ms)
            if not math.isfinite(timestamp):
                timestamp = None
        except (TypeError, ValueError, OverflowError):
            timestamp = None

        observation = {
            **features,
            "session_id": attempt["session_id"],
            "prompt_index": attempt["prompt_index"],
            "prompt_id": attempt["prompt_id"],
            "attempt_number": attempt["attempt_number"],
            "frame_sequence_index": frame_sequence_index,
            "monotonic_timestamp_ms": timestamp,
            "frame_quality_status": frame_quality_status,
        }
        attempt["observations"].append(observation)
        session.setdefault("behavioral_observations", []).append(observation)
        return observation


def close_behavioral_attempt(session, attempt):
    with session["behavioral_lock"]:
        attempt["closed"] = True


def ensure_live_behavioral_accumulator(call_session):
    """Return the one in-memory accumulator owned by this call session."""
    with call_session.setdefault("_live_behavioral_lock", threading.RLock()):
        accumulator = call_session.get("live_behavioral_accumulator")
        if accumulator is None:
            accumulator = LiveBehavioralAccumulator()
            call_session["live_behavioral_accumulator"] = accumulator
        return accumulator


def process_live_behavioral_frame(
    call_session,
    landmarks,
    monotonic_timestamp_ms,
    frame_id=None,
    frame_sequence_index=None,
    frame_hash=None,
):
    """Process a live frame without storing it or changing call state."""
    accumulator = ensure_live_behavioral_accumulator(call_session)
    return accumulator.process(
        landmarks,
        monotonic_timestamp_ms,
        frame_id=frame_id,
        frame_sequence_index=frame_sequence_index,
        frame_hash=frame_hash,
    )


def snapshot_live_behavioral(call_session):
    """Return Phase 2F.1 live_features and quality snapshot data."""
    accumulator = ensure_live_behavioral_accumulator(call_session)
    return accumulator.snapshot()


def get_session(session_id):
    """Return the live session, or None if missing/expired."""
    session = SESSIONS.get(session_id)
    if not session:
        return None
    if is_expired(session):
        return None
    return session


def action_response_window_ms(prompt_key):
    """The response window for one action. Time-based prompts whose own
    definition needs a longer hold (slow_smile 4 s, continuous_blink_5sec
    5 s) get that duration plus 1 s; everything else ACTION_RESPONSE_WINDOW_MS."""
    required = THRESHOLDS.get(prompt_key, {}).get("duration")
    if prompt_key == "occlusion":
        return ENROLLMENT_OCCLUSION_REQUIRED_MS + 1000.0
    if prompt_key in TIME_BASED_PROMPTS and required:
        return max(ACTION_RESPONSE_WINDOW_MS, float(required) + 1000.0)
    return ACTION_RESPONSE_WINDOW_MS


def _action_list(session, key, default):
    count = len(session.get("prompts") or [])
    values = session.get(key)
    if not isinstance(values, list) or len(values) != count:
        values = [default() if callable(default) else default for _ in range(count)]
        session[key] = values
    return values


def _base_action(prompt_key):
    return make_unresolved(prompt_key) if prompt_key else None


def _retry_action(session, index, previous):
    """A new random action for a retried step: never the previous action at
    this step (left/right variants count as the same action), and not one
    another step is already using when the pool allows."""
    previous_base = _base_action(previous)
    taken = {
        _base_action(prompt)
        for position, prompt in enumerate(session["prompts"])
        if position != index
    }
    pool = enrollment_prompt_pool()
    choices = [
        prompt for prompt in pool
        if _base_action(prompt) != previous_base and _base_action(prompt) not in taken
    ] or [
        prompt for prompt in pool
        if _base_action(prompt) != previous_base
    ]
    return random.choice(choices)


def reveal(session_id, index, now_ms=None):
    """Late-reveal step `index`'s action; the client learns it only now.

    The first attempt uses the action drawn when the session was created; a
    retry draws a NEW random action, never the one just failed. Directional
    actions get their left/right resolved here, server-side. The server's
    reveal time and response window are recorded for the one verify this
    reveal allows.
    """
    session = SESSIONS.get(session_id)
    if not session:
        return {"param": None, "revealed_at": None, "error": "invalid_session"}

    if is_expired(session):
        return {"param": None, "revealed_at": None, "error": "session_expired"}

    if index < 0 or index >= len(session["prompts"]):
        return {"param": None, "revealed_at": None, "error": "invalid_index"}

    tag = gaze_session_tag(session_id)
    with _GAZE_SESSION_CLAIM_LOCK:
        if session.get("dead_reason") is not None:
            ACTION_LOGGER.info(
                "ACTION_REVEAL session=%s index=%d result=REFUSED "
                "error=session_dead dead_reason=%s",
                tag, index, session["dead_reason"],
            )
            return {"param": None, "revealed_at": None, "error": "session_dead",
                    "dead_reason": session["dead_reason"]}
        if session.get("profile_committed"):
            return {"param": None, "revealed_at": None,
                    "error": "enrollment_already_completed"}
        passed = _action_list(session, "action_passed", False)
        if passed[index]:
            return {"param": None, "revealed_at": None, "error": "step_already_passed"}
        attempts = _action_list(session, "action_attempts", 0)
        awaiting = _action_list(session, "action_awaiting_verify", False)
        revealed_at = time.time() * 1000 if now_ms is None else float(now_ms)
        if awaiting[index]:
            # The latest reveal was never answered. While its window (plus
            # grace) is still open, the client must answer it. Once that has
            # passed the reveal is abandoned (the upload was lost or refused
            # before it reached the step). That counts as a failed attempt,
            # and the retry below draws a new action, so a lost upload can
            # never leave the step stuck.
            previous_revealed = _action_list(session, "action_revealed_at", None)[index]
            previous_window = _action_list(session, "action_window_ms", None)[index]
            lost = _action_list(session, "step_continuity_lost", None)[index]
            if (
                lost is None
                and previous_revealed is not None
                and previous_window is not None
                and revealed_at
                <= previous_revealed + previous_window + ACTION_NETWORK_GRACE_MS
            ):
                return {"param": None, "revealed_at": None, "error": "verify_required"}
            awaiting[index] = False
            ACTION_LOGGER.info(
                "ACTION_ATTEMPT session=%s index=%d attempt=%d action=%s "
                "result=FAIL detail=abandoned_unanswered_reveal",
                tag, index, attempts[index], session["prompts"][index],
            )
        history = _action_list(session, "action_history", list)
        previous = history[index][-1] if history[index] else None
        attempts[index] += 1
        action = (
            session["prompts"][index] if previous is None
            else _retry_action(session, index, previous)
        )
        direction = None
        if is_directional(action):
            direction = random.choice(["left", "right"])
            action = resolve_direction(make_unresolved(action), direction)
        session["prompts"][index] = action
        session["reveal_params"][index] = direction
        history[index].append(action)

        window_ms = action_response_window_ms(action)
        _action_list(session, "action_revealed_at", None)[index] = revealed_at
        _action_list(session, "action_window_ms", None)[index] = window_ms
        awaiting[index] = True
        _action_list(session, "step_continuity_lost", None)[index] = None
        session["prompt_results_by_index"][index] = None
        session["candidate_encodings"][index] = None
        if action == "occlusion" or is_head_movement_prompt(action):
            # The face may disappear only inside this action's own window:
            # under the hand (occlusion), or briefly at extreme yaw/pitch.
            session.setdefault("face_loss_windows", []).append({
                "start": revealed_at,
                "end": revealed_at + window_ms,
                "allowance": (
                    None if action == "occlusion"
                    else HEAD_MOVE_MONITOR_NO_FACE_ALLOWANCE
                ),
            })
        attempt = attempts[index]

    ACTION_LOGGER.info(
        "ACTION_REVEAL session=%s index=%d attempt=%d action=%s window_ms=%.0f",
        tag, index, attempt, action, window_ms,
    )
    return {
        "param": direction,
        "revealed_at": revealed_at,
        "prompt": action,
        "attempt": attempt,
        "response_window_ms": window_ms,
        "network_grace_ms": ACTION_NETWORK_GRACE_MS,
    }


def begin_action_verify(session, index, attempt_number, received_ms):
    """Consume the one verify the latest reveal of step `index` allows.

    Returns (timing, None) or (None, error). `timing` carries the attempt
    number, the server reveal time, the window, and how long after the
    reveal the server received this verify.
    """
    with _GAZE_SESSION_CLAIM_LOCK:
        if session.get("dead_reason") is not None:
            return None, "session_dead"
        attempts = _action_list(session, "action_attempts", 0)
        awaiting = _action_list(session, "action_awaiting_verify", False)
        if not awaiting[index]:
            return None, "not_revealed"
        if attempt_number is not None and attempt_number != attempts[index]:
            return None, "stale_attempt"
        awaiting[index] = False
        revealed_at = session["action_revealed_at"][index]
        window_ms = session["action_window_ms"][index]
        session["action_verify_index"] = index
        session["action_verify_started_ms"] = float(received_ms)
        session["action_verify_gap_cap_ms"] = min(
            float(window_ms or ACTION_RESPONSE_WINDOW_MS) + ACTION_NETWORK_GRACE_MS,
            ACTION_SUBMISSION_GAP_CAP_MS,
        )
        return {
            "attempt": attempts[index],
            "revealed_at": revealed_at,
            "window_ms": session["action_window_ms"][index],
            "elapsed_ms": float(received_ms) - revealed_at,
        }, None


def finish_action_attempt(session, index, passed):
    """Record a step attempt's outcome and return the session's dead reason."""
    with _GAZE_SESSION_CLAIM_LOCK:
        _action_list(session, "action_passed", False)[index] = bool(passed)
        _clear_submission_in_flight(session)
        return session.get("dead_reason")


def _clear_submission_in_flight(session):
    session["action_verify_started_ms"] = None
    session["action_verify_gap_cap_ms"] = None
    session["action_verify_index"] = None


def step_continuity_failure(session, index):
    """Why step `index`'s current attempt lost continuity, or None."""
    lost = session.get("step_continuity_lost")
    if not isinstance(lost, list) or not 0 <= index < len(lost):
        return None
    return lost[index]


def _active_step_indices(session):
    """Steps with an attempt in progress: revealed and not yet answered, or
    whose submission is being processed right now."""
    active = {
        position for position, waiting in enumerate(
            session.get("action_awaiting_verify") or []
        ) if waiting
    }
    if session.get("action_verify_index") is not None:
        active.add(session["action_verify_index"])
    return sorted(active)


def record_step_face_match(session, index, attempt, matched, distance, source,
                           detail=None):
    """Count a step's face-identity result and log its distance.

    A mismatch fails only that step; ENROLLMENT_MAX_CONSECUTIVE_FACE_MISMATCHES
    mismatched steps in a row end the session (dead_reason=face_mismatch).
    A matched step resets the count. matched=None is a skipped check (too
    few identity-quality frames): it neither counts nor resets. `detail`
    is appended to the log line (per-sample distances, the worst sample).
    Returns the session's dead reason.
    """
    with _GAZE_SESSION_CLAIM_LOCK:
        if matched is None:
            pass
        elif matched:
            session["consecutive_face_mismatches"] = 0
        else:
            session["consecutive_face_mismatches"] = (
                session.get("consecutive_face_mismatches", 0) + 1
            )
        strikes = session.get("consecutive_face_mismatches", 0)
        ended = (
            matched is False
            and strikes >= ENROLLMENT_MAX_CONSECUTIVE_FACE_MISMATCHES
        )
        if ended:
            session["identity_inconsistent"] = True
            if session.get("dead_reason") is None:
                session["dead_reason"] = "face_mismatch"
        dead_reason = session.get("dead_reason")
    ENROLL_LOGGER.info(
        "ENROLL_FACE_MATCH session=%s index=%d attempt=%s source=%s result=%s "
        "distance=%s threshold=%.2f consecutive_mismatches=%d/%d session_ended=%s%s",
        gaze_session_tag(session.get("session_id")), index,
        attempt if attempt is not None else "-", source,
        "skipped" if matched is None else "match" if matched else "mismatch",
        "N/A" if distance is None else f"{distance:.4f}",
        IDENTITY_MAX_DISTANCE, strikes, ENROLLMENT_MAX_CONSECUTIVE_FACE_MISMATCHES,
        ended, f" {detail}" if detail else "",
    )
    return dead_reason


def identity_references(session, exclude_index=None):
    """The session's identity references: the heartbeat samples and every
    other step's staged encoding."""
    return list(session.get("monitor_encodings", [])) + [
        staged for position, staged in enumerate(
            session.get("candidate_encodings", [])
        )
        if position != exclude_index and staged is not None
    ]


def _median(values):
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def identity_reference_distance(session, encoding, exclude_index=None):
    """Median distance from `encoding` to the session's identity references
    (None when there are none yet). The median, not the largest: one poor
    reference must not fail every later comparison (live session 7577519e)."""
    references = identity_references(session, exclude_index)
    if not references:
        return None
    return _median([l2_distance(reference, encoding) for reference in references])


def skip_action(session, index):
    """Development-only skip: the step is recorded as FAILED and the session
    can never commit an enrollment (full or partial)."""
    with _GAZE_SESSION_CLAIM_LOCK:
        _action_list(session, "action_awaiting_verify", False)[index] = False
        _action_list(session, "action_passed", False)[index] = False
        session["commit_blocked"] = "skipped_step"
    result = {
        "prompt": session["prompts"][index],
        "ok": False,
        "reaction_ms": None,
        "attempt_number": None,
        "skipped": True,
    }
    session["prompt_results"].append(result)
    session["prompt_results_by_index"][index] = result
    return result


def _end_continuity(session, reason):
    """Mark enrollment continuity broken for good and END the session,
    logging why once: reveal and verify refuse it from now on
    (session_dead, dead_reason=continuity_broken) and the client offers a
    fresh session instead."""
    if not session.get("continuity_broken"):
        session["continuity_broken_reason"] = reason
        ENROLL_LOGGER.warning(
            "Enrollment continuity broken session=%s reason=%s; session ended",
            gaze_session_tag(session.get("session_id")),
            reason,
        )
    session["continuity_broken"] = True
    kill_enrollment_session(session, CONTINUITY_DEAD_REASON)


def continuity_lost_ms(session):
    return (
        float(session.get("continuity_no_face_ms") or 0.0)
        + float(session.get("continuity_gap_ms") or 0.0)
    )


def _check_cumulative_continuity(session, reason):
    """End the session once the cumulative lost time passes the limit.
    Returns True when it did."""
    lost_ms = continuity_lost_ms(session)
    if lost_ms <= ENROLLMENT_CONTINUITY_MAX_GAP_SECONDS * 1000:
        return False
    _end_continuity(
        session,
        f"{reason} cumulative_lost_ms={lost_ms:.0f} "
        f"no_face_ms={session.get('continuity_no_face_ms', 0.0):.0f} "
        f"gap_ms={session.get('continuity_gap_ms', 0.0):.0f} "
        f"max_ms={ENROLLMENT_CONTINUITY_MAX_GAP_SECONDS * 1000:.0f}",
    )
    return True


def _break_step_continuity(session, reason):
    """A continuity break (no-face streak or heartbeat gap): fail only the
    step attempt in progress, keep completed steps, and end the session only
    when the cumulative lost time is over the limit."""
    if session.get("continuity_broken"):
        return
    if _check_cumulative_continuity(session, reason):
        return
    with _GAZE_SESSION_CLAIM_LOCK:
        steps = _active_step_indices(session)
        lost = _action_list(session, "step_continuity_lost", None)
        for index in steps:
            if lost[index] is None:
                lost[index] = reason
    ENROLL_LOGGER.warning(
        "ENROLL_CONTINUITY_STEP_FAIL session=%s reason=%s failed_steps=%s "
        "cumulative_lost_ms=%.0f max_ms=%.0f; step will be retried",
        gaze_session_tag(session.get("session_id")), reason,
        ",".join(str(index) for index in steps) or "none",
        continuity_lost_ms(session), ENROLLMENT_CONTINUITY_MAX_GAP_SECONDS * 1000,
    )


def mark_continuity_broken(session, reason):
    """Explicit camera loss (the client had no frame to send) ends the
    session at once."""
    _end_continuity(session, reason)


def kill_enrollment_session(session, reason):
    """Make an enrollment session unusable after an identity failure."""
    with _GAZE_SESSION_CLAIM_LOCK:
        if session.get("dead_reason") is None:
            session["dead_reason"] = str(reason)
        return session["dead_reason"]


def _unexcused_gap_ms(session, start_ms, end_ms):
    """How much of the heartbeat gap [start_ms, end_ms] is NOT excused.

    Only an in-flight step submission excuses a gap, from the moment the
    server began processing it for at most action_verify_gap_cap_ms
    (response window + grace, capped at ACTION_SUBMISSION_GAP_CAP_MS).
    A submission still "in flight" past its cap has timed out: the flag is
    cleared so it cannot excuse anything later.
    """
    gap = end_ms - start_ms
    started = session.get("action_verify_started_ms")
    cap = session.get("action_verify_gap_cap_ms")
    if started is None or cap is None:
        return gap
    excused_start = max(start_ms, started)
    excused_end = min(end_ms, started + cap)
    if end_ms >= started + cap:
        _clear_submission_in_flight(session)
    return gap - max(0.0, excused_end - excused_start)


def _excuse_missing_face(session, timestamp_ms):
    """Whether a heartbeat without a face at `timestamp_ms` is excused.

    Only inside a revealed action's own response window: an occlusion
    window excuses any number (the hand covers the face), a head-turn/nod
    window at most its `allowance` heartbeats (MediaPipe briefly loses a
    face at extreme yaw; ~1 s at one heartbeat per second).
    """
    for window in session.get("face_loss_windows", []):
        if not window["start"] <= timestamp_ms <= window["end"]:
            continue
        if window["allowance"] is None:
            return True
        if window["allowance"] > 0:
            window["allowance"] -= 1
            return True
    return False


def check_monitor_continuity(session, timestamps, face_present_flags, face_counts=None):
    """Update session continuity flag from a batch of monitor frames.

    timestamps: list of ms (float) or None, one per monitor frame.
    face_present_flags: one per monitor frame: True/False (landmarks found
    or not), or None for a heartbeat that ARRIVED but was not processed
    (server busy / rate limited): it proves the client is still sending, so
    it counts against the gap, but says nothing about the face.
    face_counts: optional, one per monitor frame: the face count as
    enrollment counts it (2 = a second face large enough to matter), or
    None when unknown. CONTINUITY_MAX_CONSECUTIVE_MULTIPLE_FACES such
    heartbeats in a row break step continuity like a no-face streak.
    """
    consecutive_no_face = session.setdefault("monitor_consecutive_no_face", 0)
    consecutive_multiple = session.setdefault("monitor_consecutive_multiple_faces", 0)

    for i, present in enumerate(face_present_flags):
        count = face_counts[i] if face_counts is not None and i < len(face_counts) else None
        if present is not None and count is not None:
            # Only a processed heartbeat says anything about extra faces.
            consecutive_multiple = consecutive_multiple + 1 if count >= 2 else 0
        if consecutive_multiple >= CONTINUITY_MAX_CONSECUTIVE_MULTIPLE_FACES:
            _break_step_continuity(
                session, f"multiple_faces count={consecutive_multiple}"
            )
            consecutive_multiple = 0

        ts = timestamps[i] if i < len(timestamps) else None
        previous_ts = session["last_monitor_ts"]

        if ts is not None and previous_ts is not None:
            unexcused_gap = _unexcused_gap_ms(session, previous_ts, ts)
            if unexcused_gap > CONTINUITY_GAP_MS:
                session["continuity_gap_ms"] = (
                    session.get("continuity_gap_ms", 0.0) + unexcused_gap
                )
                _break_step_continuity(
                    session, f"monitor_gap gap_ms={unexcused_gap:.0f}"
                )

        if ts is not None:
            session["last_monitor_ts"] = max(ts, previous_ts or ts)

        if present is None:
            pass
        elif present:
            consecutive_no_face = 0
        elif ts is not None and _excuse_missing_face(session, ts):
            pass
        else:
            consecutive_no_face += 1
            if ts is not None and previous_ts is not None and ts > previous_ts:
                # Time since the previous heartbeat, at most one gap's worth
                # (a longer gap is already counted as gap time above).
                session["continuity_no_face_ms"] = (
                    session.get("continuity_no_face_ms", 0.0)
                    + min(ts - previous_ts, CONTINUITY_GAP_MS)
                )
                _check_cumulative_continuity(
                    session, f"no_face count={consecutive_no_face}"
                )

        if consecutive_no_face >= CONTINUITY_MAX_CONSECUTIVE_NO_FACE:
            _break_step_continuity(
                session, f"consecutive_no_face count={consecutive_no_face}"
            )
            consecutive_no_face = 0

    session["monitor_consecutive_no_face"] = consecutive_no_face
    session["monitor_consecutive_multiple_faces"] = consecutive_multiple
    if session.get("last_monitor_ts") is not None:
        session["face_loss_windows"] = [
            window for window in session.get("face_loss_windows", [])
            if window["end"] > session["last_monitor_ts"]
        ]


def note_unprocessed_heartbeat(session, timestamp_ms):
    """A heartbeat the server did not process (busy, rate limited): an
    arrival for the gap check, never a missing face."""
    check_monitor_continuity(session, [timestamp_ms], [None])


def l2_distance(a, b):
    """Simple L2 distance between two equal-length encoding vectors."""
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


def check_identity_consistency(session):
    """Update session identity flag from max pairwise distance across
    monitor and staged prompt encodings."""
    encs = session.get("monitor_encodings", []) + [
        encoding for encoding in session.get("candidate_encodings", [])
        if encoding is not None
    ]
    if len(encs) < 2:
        return

    max_dist = 0.0
    for i in range(len(encs)):
        for j in range(i + 1, len(encs)):
            dist = l2_distance(encs[i], encs[j])
            if dist > max_dist:
                max_dist = dist

    if max_dist > IDENTITY_MAX_DISTANCE:
        session["identity_inconsistent"] = True


def begin_prompt_attempt(session, prompt_index):
    if session is None:
        return
    if not 0 <= prompt_index < len(session["prompts"]):
        return

    session["prompt_results_by_index"][prompt_index] = None
    session["candidate_encodings"][prompt_index] = None


def stage_candidate_encoding(session, prompt_index, encoding):
    if session is None:
        return
    if not 0 <= prompt_index < len(session["prompts"]):
        return

    session["candidate_encodings"][prompt_index] = encoding


# Steps whose face was checked (a staged encoding) needed before an
# enrollment is saved. A step may pass without one when too few of its
# frames were good enough to check identity (identity=insufficient_frames).
ENROLLMENT_MIN_FACE_EVIDENCE_STEPS = 2


def face_evidence_steps(session, exclude_index=None):
    return [
        position for position, encoding in enumerate(session.get("candidate_encodings", []))
        if encoding is not None and position != exclude_index
    ]


def get_candidate_encodings(session):
    """The staged step encodings, or None with fewer than
    ENROLLMENT_MIN_FACE_EVIDENCE_STEPS of them."""
    encodings = session.get("candidate_encodings", [])
    if len(encodings) != len(session["prompts"]):
        return None
    staged = [encoding for encoding in encodings if encoding is not None]
    if len(staged) < min(ENROLLMENT_MIN_FACE_EVIDENCE_STEPS, len(encodings)):
        return None
    return staged


def step_in_progress(session):
    """True while any enrollment step is revealed and not yet answered."""
    return bool(_active_step_indices(session))


def record_prompt_result(
    session,
    prompt,
    ok,
    reaction_ms=None,
    prompt_index=None,
    attempt_number=None,
):
    if session is None:
        return
    result = {
        "prompt": prompt,
        "ok": ok,
        "reaction_ms": reaction_ms,
        "attempt_number": attempt_number,
    }
    session["prompt_results"].append(result)

    if (
        prompt_index is not None
        and 0 <= prompt_index < len(session["prompt_results_by_index"])
    ):
        session["prompt_results_by_index"][prompt_index] = result


def all_prompt_results_passed(session):
    results = session.get("prompt_results_by_index", [])
    return (
        bool(results)
        and len(results) == len(session["prompts"])
        and all(result is not None and result["ok"] for result in results)
    )


def is_last_prompt(session, prompt_index):
    return prompt_index is not None and prompt_index >= len(session["prompts"]) - 1


def session_flags(session):
    return {
        "continuity_ok": not session["continuity_broken"],
        "identity_consistent": not session["identity_inconsistent"],
    }


# ════════════════════════════════════════════════════════════════════════════
# Gaze-following ("look at the dot") challenge.
#
# A gaze session is its own SESSIONS entry (kind="gaze"), separate from the
# action-prompt session created by create_session() — per the placement
# decision, the gaze test is its own step BEFORE the random action prompts
# (head must stay neutral/still, which would conflict with head-turn/nod
# prompts sharing a session). Targets are picked server-side and revealed
# ONE AT A TIME via reveal_gaze(), same late-reveal principle as the action
# prompts' directional reveal — the client never sees the full sequence.
# ════════════════════════════════════════════════════════════════════════════

# 3x3 grid: corners + center + edge-midpoints, normalized to [-1, 1].
# Every target asks for a movement away from the centre the eyes start on
# (the client shows a centre fixation dot first). The centre itself is not a
# target: a still image "passes" it with zero movement. Straight up/down
# targets are shown only in GAZE_VERTICAL_MODE shadow (where they always
# pass, to collect vertical measurements) and on (where corners are also
# judged on both axes); in off every target is judged on x alone.
GAZE_HORIZONTAL_TARGETS = [
    (-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0),  # corners
    (-1.0, 0.0), (1.0, 0.0),                             # side midpoints
]
GAZE_VERTICAL_ONLY_TARGETS = [(0.0, -1.0), (0.0, 1.0)]   # top, bottom midpoints
GAZE_TARGET_POOL = GAZE_HORIZONTAL_TARGETS + (
    GAZE_VERTICAL_ONLY_TARGETS if GAZE_VERTICAL_MODE != "off" else []
)

GAZE_ENROLL_DOT_COUNT = 3
# A join gaze session needs at least this many dots (the client shows 3).
GAZE_JOIN_DOT_COUNT = 3

# Development calibration run (GAZE_VERTICAL_MODE=shadow, APP_ENV=development
# only; api/main.py /enroll/gaze-calibration): this many dots in each of the
# four straight directions, in a shuffled order. Every dot is shown once,
# passed or not, and judged and logged like a normal attempt (calibration=true).
GAZE_CALIBRATION_DIRECTIONS = [(0.0, -1.0), (0.0, 1.0), (-1.0, 0.0), (1.0, 0.0)]
GAZE_CALIBRATION_DOTS_PER_DIRECTION = 8


def gaze_calibration_targets(rng=None):
    """32 targets, 8 each of up, down, left, right, shuffled."""
    targets = [
        target for target in GAZE_CALIBRATION_DIRECTIONS
        for _ in range(GAZE_CALIBRATION_DOTS_PER_DIRECTION)
    ]
    (rng or random).shuffle(targets)
    return targets


def is_gaze_calibration(session):
    return bool(session) and session.get("calibration") is True


def gaze_log_calibration(session):
    """The calibration= value on GAZE_* log lines."""
    return "true" if is_gaze_calibration(session) else "false"

# A reveal repeated this soon while its verify is still outstanding returns
# the same target for free (the client shows a dot for 2.5 s, then uploads).
# Later than this the old reveal is abandoned: that dot failed.
GAZE_REVEAL_REPEAT_MS = 5000

# Retries are per SEQUENCE, not per dot. A sequence is one run through every
# dot of the session, each with a random target picked when it is revealed.
# Any counted failure (a missed dot, a bad capture, a reveal left
# unanswered) ends the sequence; the next try is a fresh sequence from dot 1
# with new random targets, so a failed dot is never retried on its own until
# it happens to come up in the one direction a replay knows. An attempt that
# could not be judged for a reason outside the gaze itself (counted=False:
# the face was turned away) does not end the sequence: the same dot is shown
# again with a new target. A session is dead once its last allowed sequence
# fails. Calibration runs are not limited (every dot is shown once, passed
# or not).
GAZE_JOIN_MAX_SEQUENCES = _positive_int_env("GAZE_JOIN_MAX_SEQUENCES", 2)
GAZE_ENROLL_MAX_SEQUENCES = _positive_int_env("GAZE_ENROLL_MAX_SEQUENCES", 3)
if (os.getenv("GAZE_JOIN_MAX_ATTEMPTS_PER_STEP") or "").strip():
    raise RuntimeError(
        "GAZE_JOIN_MAX_ATTEMPTS_PER_STEP was replaced by GAZE_JOIN_MAX_SEQUENCES "
        "and GAZE_ENROLL_MAX_SEQUENCES (retries are per 3-dot sequence now)"
    )


def gaze_sequence_limit(session):
    """Sequences a gaze session may use: GAZE_ENROLL_MAX_SEQUENCES for
    enrollment, GAZE_JOIN_MAX_SEQUENCES for join, None (unlimited) for a
    development calibration run."""
    if is_gaze_calibration(session):
        return None
    if session.get("enrollment_session_id"):
        return GAZE_ENROLL_MAX_SEQUENCES
    return GAZE_JOIN_MAX_SEQUENCES


def gaze_sequence_number(session):
    """1-based number of the sequence in progress (or the last one used)."""
    value = session.get("gaze_sequence")
    return value if type(value) is int and value >= 1 else 1


def gaze_sequences_remaining(session):
    """Sequences still usable, the one in progress included; 0 once the
    session is dead, None when unlimited."""
    limit = gaze_sequence_limit(session)
    if limit is None:
        return None
    if session.get("dead_reason") is not None:
        return 0
    return max(0, limit - gaze_sequence_number(session) + 1)


def gaze_sequence_label(session):
    """"2/3" style label for logs ("2/unlimited" for calibration)."""
    return f"{gaze_sequence_number(session)}/{gaze_sequence_limit(session) or 'unlimited'}"


def gaze_judged_direction(target):
    """The direction the judge actually checks for a target: the sign of x,
    plus the sign of y only when GAZE_VERTICAL_MODE is on. Off and shadow
    judge x alone, so (-1,-1), (-1,0) and (-1,1) are all "left" there, and a
    straight up/down target (shadow only, never judged) is (0, 0)."""
    x, y = target
    horizontal = (x > 0) - (x < 0)
    vertical = (y > 0) - (y < 0) if GAZE_VERTICAL_MODE == "on" else 0
    return horizontal, vertical


def _pick_gaze_target(session, index, rng=None):
    """A random target for `index` of the sequence in progress.

    Never the target this index showed last (in this sequence or the one
    before), and the last dot of a sequence is never judged in the same
    direction as every earlier dot, so no sequence is left-left-left: a
    replay that only ever looks one way fails every sequence.
    """
    rng = rng or random
    last_targets = session["last_revealed_target"]
    pool = list(GAZE_TARGET_POOL)
    dot_count = len(last_targets)
    if dot_count > 1 and index == dot_count - 1:
        earlier = {
            gaze_judged_direction(target)
            for target in last_targets[:index] if target is not None
        }
        if len(earlier) == 1:
            pool = [t for t in pool if gaze_judged_direction(t) not in earlier] or pool
    previous = last_targets[index]
    choices = [t for t in pool if t != previous] or pool
    return rng.choice(choices)


def _end_gaze_sequence_locked(session, reason):
    """The sequence in progress failed (caller holds the claim lock).

    With a sequence left, every dot is reset for a fresh one from dot 1;
    otherwise the session dies as attempts_exhausted. Returns "RESTARTED",
    "EXHAUSTED" or "DEAD" (already dead for another reason).
    """
    failed_sequence = gaze_sequence_number(session)
    limit = gaze_sequence_limit(session)
    if session.get("dead_reason") is not None:
        outcome = "DEAD"
    elif limit is not None and failed_sequence >= limit:
        session["dead_reason"] = "attempts_exhausted"
        outcome = "EXHAUSTED"
    else:
        count = len(session.get("gaze_results") or [])
        session["gaze_sequence"] = failed_sequence + 1
        session["gaze_results"] = [None] * count
        session["gaze_revealed_at"] = [None] * count
        session["gaze_verified_at"] = [None] * count
        session["gaze_step_encodings"] = [None] * count
        session["gaze_awaiting_verify"] = [False] * count
        session["gaze_dot_tries"] = [0] * count
        # last_revealed_target is kept: the new sequence avoids repeating it.
        outcome = "RESTARTED"
    GAZE_LOGGER.info(
        "GAZE_SEQUENCE session=%s sequence=%d/%s result=FAILED reason=%s next=%s "
        "dead_reason=%s",
        gaze_session_tag(session.get("session_id")), failed_sequence,
        limit or "unlimited", reason, outcome, session.get("dead_reason") or "-",
    )
    return outcome


def gaze_session_tag(session_id):
    """Short, log-safe handle for a gaze session id."""
    return str(session_id or "-")[:8]


def _gaze_list(session, key):
    """Per-index list stored on a gaze session, created if an older session
    dict lacks it, so state added later never KeyErrors on existing ones."""
    count = len(session.get("gaze_results") or [])
    values = session.get(key)
    if not isinstance(values, list) or len(values) != count:
        default = {"gaze_dot_tries": 0, "gaze_awaiting_verify": False}.get(key)
        values = [default] * count
        session[key] = values
    return values


def gaze_session_dead_reason(session):
    return session.get("dead_reason") if session else None


def kill_gaze_session(session, reason):
    """Mark a gaze session permanently unusable. The first reason sticks."""
    with _GAZE_SESSION_CLAIM_LOCK:
        if session.get("dead_reason") is None:
            session["dead_reason"] = str(reason)
        return session["dead_reason"]


def create_gaze_session(phone=None, dot_count=GAZE_ENROLL_DOT_COUNT,
                        calibration_targets=None):
    """Create a dedicated gaze-challenge session. Returns (session_id, session).

    Targets are NOT pre-sampled up front. Each index's position is chosen
    when reveal_gaze() is first called for it in a sequence (and again after
    an uncounted try), so the full sequence is never known ahead of time,
    not even server-side. `last_revealed_target[i]` holds whatever was most
    recently revealed for index i (None until first reveal) and is what
    verification checks against.
    """
    evict_expired_sessions()
    if calibration_targets is not None:
        # A calibration run: one planned target per dot, in this order.
        dot_count = len(calibration_targets)
    if type(dot_count) is not int or dot_count < 1:
        raise ValueError("dot_count must be a positive integer")
    if calibration_targets is None:
        dot_count = min(dot_count, len(GAZE_TARGET_POOL))

    session_id = uuid4().hex
    session = {
        "kind": "gaze",
        "session_id": session_id,
        "phone": phone,
        "created": time.time(),
        "dot_count": dot_count,
        # Sequence in progress (1-based); see GAZE_JOIN_MAX_SEQUENCES.
        "gaze_sequence": 1,
        "last_revealed_target": [None] * dot_count,
        "gaze_revealed_at": [None] * dot_count,
        "gaze_verified_at": [None] * dot_count,
        "gaze_results": [None] * dot_count,
        # Reveals of each index in the current sequence (an uncounted try
        # re-reveals the same index). For logs only; limits are per sequence.
        "gaze_dot_tries": [0] * dot_count,
        # True between a reveal and the one verify allowed against it.
        "gaze_awaiting_verify": [False] * dot_count,
        # Mean face encoding of each PASSED step's frames, for the join's
        # same-person check across steps. Only set for join gaze sessions.
        "gaze_step_encodings": [None] * dot_count,
        "dead_reason": None,
    }
    if calibration_targets is not None:
        session["calibration"] = True
        session["calibration_targets"] = [
            (float(x), float(y)) for x, y in calibration_targets
        ]
    with _GAZE_SESSION_CLAIM_LOCK:
        SESSIONS[session_id] = session
    return session_id, session


def is_gaze_session(session):
    return bool(session) and session.get("kind") == "gaze"


def gaze_sequence_fields(session):
    """sequence, plus max_sequences and sequences_remaining when limited:
    what reveal and verify responses tell the client."""
    fields = {"sequence": gaze_sequence_number(session)}
    limit = gaze_sequence_limit(session)
    if limit is not None:
        fields["max_sequences"] = limit
        fields["sequences_remaining"] = gaze_sequences_remaining(session)
    return fields


def reveal_gaze(session_id, index):
    """Late-reveal the target for `index`, resolved/stored server-side.

    A dot that has not passed in this sequence gets a fresh random target
    (_pick_gaze_target). A dot already passed returns its recorded target
    (a stale client re-fetch costs nothing). A repeat within
    GAZE_REVEAL_REPEAT_MS of a reveal still waiting for its verify returns
    the same target. A reveal left unanswered longer than that is a failed
    dot: the sequence ends (see GAZE_JOIN_MAX_SEQUENCES) and this call
    reports gaze_sequence_failed (or the dead session) instead of a target.
    """
    session = SESSIONS.get(session_id)
    if not is_gaze_session(session):
        return {"x": None, "y": None, "revealed_at": None, "error": "invalid_session"}

    if is_expired(session):
        return {"x": None, "y": None, "revealed_at": None, "error": "session_expired"}

    last_targets = session["last_revealed_target"]
    if index < 0 or index >= len(last_targets):
        return {"x": None, "y": None, "revealed_at": None, "error": "invalid_index"}

    tag = gaze_session_tag(session_id)
    with _GAZE_SESSION_CLAIM_LOCK:
        dead_reason = session.get("dead_reason")
        if dead_reason is not None:
            GAZE_LOGGER.info(
                "GAZE_REVEAL session=%s index=%d sequence=%s result=REFUSED "
                "error=gaze_session_dead dead_reason=%s",
                tag, index, gaze_sequence_label(session), dead_reason,
            )
            return {
                "x": None,
                "y": None,
                "revealed_at": None,
                "error": "gaze_session_dead",
                "dead_reason": dead_reason,
            }

        results = session["gaze_results"]
        calibration = is_gaze_calibration(session)
        if calibration and results[index] is not None:
            # A calibration dot is shown once; it is never retried.
            return {"x": None, "y": None, "revealed_at": None,
                    "error": "calibration_dot_done"}
        if (
            any(result is None for result in results[:index]) if calibration
            else any(result is not True for result in results[:index])
        ):
            return {
                "x": None,
                "y": None,
                "revealed_at": None,
                "error": "challenge_order_required",
                **gaze_sequence_fields(session),
            }
        tries = _gaze_list(session, "gaze_dot_tries")
        awaiting = _gaze_list(session, "gaze_awaiting_verify")
        now_ms = time.time() * 1000
        previous_revealed_at = session["gaze_revealed_at"][index]
        if results[index]:
            # Already passed — position is fixed in history, don't re-roll it.
            target_x, target_y = last_targets[index]
        elif (
            awaiting[index]
            and previous_revealed_at is not None
            and now_ms - previous_revealed_at <= GAZE_REVEAL_REPEAT_MS
        ):
            # A repeat of a reveal that is still waiting for its verify (a
            # double click, a client retry): the SAME target, no new roll.
            # It discloses nothing new, and the one verify this reveal
            # allows still decides the dot.
            target_x, target_y = last_targets[index]
            GAZE_LOGGER.info(
                "GAZE_REVEAL session=%s index=%d sequence=%s dot_try=%d "
                "result=REPEATED target=(%.1f,%.1f)",
                tag, index, gaze_sequence_label(session), tries[index],
                target_x, target_y,
            )
            return {
                "x": target_x,
                "y": target_y,
                "revealed_at": previous_revealed_at,
                "repeated": True,
                **gaze_sequence_fields(session),
            }
        elif awaiting[index] and not calibration:
            # The target was shown and never answered: a failed dot. Asking
            # again must not be a free look at a new target.
            outcome = _end_gaze_sequence_locked(session, "reveal_abandoned")
            GAZE_LOGGER.info(
                "GAZE_REVEAL session=%s index=%d result=REFUSED "
                "error=gaze_sequence_failed reason=reveal_abandoned next=%s",
                tag, index, outcome,
            )
            if session.get("dead_reason") is not None:
                return {
                    "x": None,
                    "y": None,
                    "revealed_at": None,
                    "error": "gaze_session_dead",
                    "dead_reason": session["dead_reason"],
                }
            return {
                "x": None,
                "y": None,
                "revealed_at": None,
                "error": "gaze_sequence_failed",
                "reason": "reveal_abandoned",
                "next_index": 0,
                **gaze_sequence_fields(session),
            }
        else:
            tries[index] += 1
            awaiting[index] = True
            if calibration:
                target_x, target_y = session["calibration_targets"][index]
            else:
                target_x, target_y = _pick_gaze_target(session, index)
            last_targets[index] = (target_x, target_y)

        revealed_at = now_ms
        session["gaze_revealed_at"][index] = revealed_at
        dot_try = tries[index]
        sequence_label = gaze_sequence_label(session)
        fields = gaze_sequence_fields(session)

    GAZE_LOGGER.info(
        "GAZE_REVEAL session=%s index=%d sequence=%s dot_try=%d target=(%.1f,%.1f) "
        "judged_direction=%+d,%+d calibration=%s",
        tag, index, sequence_label, dot_try, target_x, target_y,
        *gaze_judged_direction((target_x, target_y)),
        gaze_log_calibration(session),
    )
    return {
        "x": target_x,
        "y": target_y,
        "revealed_at": revealed_at,
        **fields,
    }


def begin_gaze_verify(session, index):
    """Consume the one verify the latest reveal of `index` allows.

    Returns (sequence_number, None) or (None, error). A verify with no
    outstanding reveal is refused, so a client can no longer re-post frames
    against the same revealed target over and over.
    """
    with _GAZE_SESSION_CLAIM_LOCK:
        if session.get("dead_reason") is not None:
            return None, "gaze_session_dead"
        awaiting = _gaze_list(session, "gaze_awaiting_verify")
        if not 0 <= index < len(awaiting):
            return None, "invalid_index"
        if not awaiting[index]:
            return None, "not_revealed"
        awaiting[index] = False
        return gaze_sequence_number(session), None


def record_gaze_result(session, index, passed, step_encoding=None, counted=True,
                       reason=None):
    """Store the outcome of one dot's verify.

    `step_encoding` is the mean face encoding of the step's frames; it is
    kept only for a pass. counted=False (the attempt could not be judged:
    the face was turned away) records nothing: the dot stays open and its
    next reveal shows a new target, without using up a sequence. A counted
    failure ends the sequence (_end_gaze_sequence_locked, `reason` is
    logged); a calibration dot just records its result. Returns the
    session's dead_reason (None while alive).
    """
    with _GAZE_SESSION_CLAIM_LOCK:
        results = session.get("gaze_results")
        if results is None or not 0 <= index < len(results):
            return session.get("dead_reason")
        # An outcome answers the outstanding reveal, so the next reveal is a
        # real new try (new target), never a free repeat.
        _gaze_list(session, "gaze_awaiting_verify")[index] = False
        calibration = is_gaze_calibration(session)
        if not counted and not calibration:
            return session.get("dead_reason")
        result = bool(passed)
        if not result and not calibration:
            _end_gaze_sequence_locked(session, reason or "dot_failed")
            return session.get("dead_reason")
        results[index] = result
        verified_at = session.setdefault("gaze_verified_at", [None] * len(results))
        if len(verified_at) == len(results):
            verified_at[index] = time.time() * 1000 if result else None
        step_encodings = _gaze_list(session, "gaze_step_encodings")
        step_encodings[index] = (
            [float(value) for value in step_encoding]
            if result and step_encoding is not None
            else None
        )
        return session.get("dead_reason")


def add_gaze_identity_job(session, job):
    """Remember a background face check started for this gaze session."""
    with _GAZE_SESSION_CLAIM_LOCK:
        session.setdefault("gaze_identity_jobs", []).append(job)


def gaze_identity_jobs(session):
    with _GAZE_SESSION_CLAIM_LOCK:
        return list(session.get("gaze_identity_jobs") or [])


def store_gaze_step_encoding(session, index, encoding, max_distance, store,
                             sequence=None):
    """Atomically check a step's mean face encoding against every other
    finished step, then (when `store`, i.e. the attempt passed) keep it.

    Steps finish in the background in any order; whichever of two steps
    finishes second compares itself with the first, so every pair is
    checked. A distance at or beyond `max_distance` kills the session.
    A check from an earlier `sequence` than the one in progress still
    compares (and can kill), but never stores into the new sequence.
    Returns (consistent, max_step_distance or None).
    """
    with _GAZE_SESSION_CLAIM_LOCK:
        step_encodings = _gaze_list(session, "gaze_step_encodings")
        distances = [
            l2_distance(other, encoding)
            for position, other in enumerate(step_encodings)
            if position != index and other is not None
        ]
        worst = max(distances) if distances else None
        if any(not math.isfinite(d) or d >= max_distance for d in distances):
            if session.get("dead_reason") is None:
                session["dead_reason"] = "face_inconsistent_across_steps"
            return False, worst
        results = session.get("gaze_results") or []
        same_sequence = sequence is None or sequence == gaze_sequence_number(session)
        if (
            store and same_sequence
            and 0 <= index < len(results) and results[index] is True
        ):
            step_encodings[index] = [float(value) for value in encoding]
        return True, worst


def gaze_step_passed(session):
    """The gaze step as a whole passes only once every dot has been
    verified, and every one of them passed."""
    results = session.get("gaze_results") if session else None
    if not results or any(r is None for r in results):
        return False
    return all(results)


def gaze_session_passed_for_join(session):
    """Validate the complete server-recorded minimum gaze challenge for joining."""
    if not is_gaze_session(session):
        return False
    if session.get("dead_reason") is not None:
        return False
    if is_gaze_calibration(session):
        return False                  # a development calibration run, never a join
    dot_count = session.get("dot_count")
    if (
        type(dot_count) is not int
        or dot_count < GAZE_JOIN_DOT_COUNT
        or dot_count > len(GAZE_TARGET_POOL)
    ):
        return False

    targets = session.get("last_revealed_target")
    revealed_at = session.get("gaze_revealed_at")
    verified_at = session.get("gaze_verified_at")
    results = session.get("gaze_results")
    if any(
        not isinstance(values, list) or len(values) != dot_count
        for values in (targets, revealed_at, verified_at, results)
    ):
        return False
    if not all(result is True for result in results):
        return False

    created = session.get("created")
    if (
        not isinstance(created, (int, float))
        or isinstance(created, bool)
        or not math.isfinite(created)
    ):
        return False
    created_ms = created * 1000
    now_ms = time.time() * 1000
    for target, reveal_time, verify_time in zip(targets, revealed_at, verified_at):
        if not isinstance(target, (tuple, list)) or tuple(target) not in GAZE_TARGET_POOL:
            return False
        if (
            not isinstance(reveal_time, (int, float))
            or isinstance(reveal_time, bool)
            or not isinstance(verify_time, (int, float))
            or isinstance(verify_time, bool)
            or not math.isfinite(reveal_time)
            or not math.isfinite(verify_time)
            or reveal_time < created_ms
            or verify_time < reveal_time
            or verify_time > now_ms
        ):
            return False
    return True


def claim_gaze_session_for_join(session_id, phone):
    """Atomically consume a passed gaze session for one join attempt.

    Returns the consumed session (so the caller can check the per-step face
    evidence it carries), or None when it cannot be used.
    """
    with _GAZE_SESSION_CLAIM_LOCK:
        session = SESSIONS.get(session_id) if session_id else None
        if session is not None:
            assert_owner(session, phone)

        if (
            not is_gaze_session(session)
            or is_expired(session)
            or not gaze_session_passed_for_join(session)
            or session.get("join_consumed")
        ):
            return None

        session["join_consumed"] = True
        return session
