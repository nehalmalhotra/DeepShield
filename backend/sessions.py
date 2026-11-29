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
import random
import threading
import time
from uuid import uuid4

from validators.behavioralFeatures import BehavioralFeatureExtractor
from validators.liveBehavioralAccumulator import LiveBehavioralAccumulator

SESSION_TIMEOUT_SECONDS = 600

# Gaze challenge attempts (reveal + verify) are logged one line each. The
# server has no logging config, so without its own handler logger.info is
# dropped under uvicorn; give this logger one so every attempt reaches stderr.
GAZE_LOGGER = logging.getLogger("deepshield.gaze")
if not GAZE_LOGGER.handlers:
    _gaze_handler = logging.StreamHandler()
    _gaze_handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    GAZE_LOGGER.addHandler(_gaze_handler)
    GAZE_LOGGER.setLevel(logging.INFO)
CONTINUITY_GAP_MS = 4000
CONTINUITY_MAX_CONSECUTIVE_NO_FACE = 3
IDENTITY_MAX_DISTANCE = 0.6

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


def is_expired(session):
    return time.time() - session["created"] > SESSION_TIMEOUT_SECONDS


def create_session(phone=None, prompt_count=3):
    """Create a new enrollment session, returns (session_id, session)."""
    evict_expired_sessions()
    selected = random.sample(PROMPTS, prompt_count)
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
        "last_monitor_ts": None,
        "monitor_consecutive_no_face": 0,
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
        if attempt_number != latest_number + 1:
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


def reveal(session_id, index):
    """Late-reveal a directional prompt's param, resolved server-side."""
    session = SESSIONS.get(session_id)
    if not session:
        return {"param": None, "revealed_at": None, "error": "invalid_session"}

    if is_expired(session):
        return {"param": None, "revealed_at": None, "error": "session_expired"}

    if index < 0 or index >= len(session["prompts"]):
        return {"param": None, "revealed_at": None, "error": "invalid_index"}

    full_prompt = session["prompts"][index]
    if not is_directional(full_prompt):
        return {"param": None, "revealed_at": time.time() * 1000}

    direction = random.choice(["left", "right"])
    session["reveal_params"][index] = direction

    unresolved = make_unresolved(full_prompt)
    session["prompts"][index] = resolve_direction(unresolved, direction)

    return {"param": direction, "revealed_at": time.time() * 1000}


def _break_continuity(session, reason):
    """Mark enrollment continuity broken (sticky) and log why, once."""
    if not session.get("continuity_broken"):
        session["continuity_broken_reason"] = reason
        logging.getLogger("deepshield.enrollment").warning(
            "Enrollment continuity broken session=%s reason=%s",
            gaze_session_tag(session.get("session_id")),
            reason,
        )
    session["continuity_broken"] = True


def check_monitor_continuity(session, timestamps, face_present_flags):
    """Update session continuity flag from a batch of monitor frames.

    timestamps: list of ms (float) or None, one per monitor frame.
    face_present_flags: list of bool, one per monitor frame (landmarks found).
    """
    consecutive_no_face = session.setdefault("monitor_consecutive_no_face", 0)

    for i, present in enumerate(face_present_flags):
        ts = timestamps[i] if i < len(timestamps) else None

        if ts is not None and session["last_monitor_ts"] is not None:
            gap = ts - session["last_monitor_ts"]
            if gap > CONTINUITY_GAP_MS:
                _break_continuity(session, f"monitor_gap gap_ms={gap:.0f}")

        if ts is not None:
            session["last_monitor_ts"] = ts

        if present:
            consecutive_no_face = 0
        else:
            consecutive_no_face += 1

        if consecutive_no_face >= CONTINUITY_MAX_CONSECUTIVE_NO_FACE:
            _break_continuity(
                session, f"consecutive_no_face count={consecutive_no_face}"
            )

    session["monitor_consecutive_no_face"] = consecutive_no_face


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


def get_candidate_encodings(session):
    encodings = session.get("candidate_encodings", [])
    if len(encodings) != len(session["prompts"]):
        return None
    if not encodings or any(encoding is None for encoding in encodings):
        return None
    return list(encodings)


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
GAZE_TARGET_POOL = [
    (-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0),  # corners
    (0.0, 0.0),                                           # center
    (0.0, -1.0), (0.0, 1.0), (-1.0, 0.0), (1.0, 0.0),      # edge midpoints
]

GAZE_ENROLL_DOT_COUNT = 3
GAZE_JOIN_DOT_COUNT = 2

# Each dot index gets at most this many attempts. One attempt is one reveal
# (a fresh random target) followed by at most one verify against it. When an
# index has used them all without passing, the whole gaze session is dead:
# reveal and verify both refuse it, it can never be claimed for a join, and
# the client must request a new challenge (new session, new random targets).
GAZE_MAX_ATTEMPTS_PER_STEP = 2


def gaze_session_tag(session_id):
    """Short, log-safe handle for a gaze session id."""
    return str(session_id or "-")[:8]


def _gaze_list(session, key):
    """Per-index list stored on a gaze session, created if an older session
    dict lacks it, so state added later never KeyErrors on existing ones."""
    count = len(session.get("gaze_results") or [])
    values = session.get(key)
    if not isinstance(values, list) or len(values) != count:
        default = {"gaze_attempts": 0, "gaze_awaiting_verify": False}.get(key)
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


def create_gaze_session(phone=None, dot_count=GAZE_ENROLL_DOT_COUNT):
    """Create a dedicated gaze-challenge session. Returns (session_id, session).

    Targets are NOT pre-sampled up front (that let a failed retry always
    reveal the exact same position — see reveal_gaze()'s replay-resistance
    note). Instead each index's position is chosen lazily, the first time
    reveal_gaze() is called for it, and re-rolled on every subsequent
    reveal until that dot PASSES. `last_revealed_target[i]` holds whatever
    was most recently revealed for index i (None until first reveal) and
    is what verification checks against — the full sequence is still never
    returned to the client up front.
    """
    evict_expired_sessions()
    if type(dot_count) is not int or dot_count < 1:
        raise ValueError("dot_count must be a positive integer")
    dot_count = min(dot_count, len(GAZE_TARGET_POOL))

    session_id = uuid4().hex
    session = {
        "kind": "gaze",
        "phone": phone,
        "created": time.time(),
        "dot_count": dot_count,
        "last_revealed_target": [None] * dot_count,
        "gaze_revealed_at": [None] * dot_count,
        "gaze_verified_at": [None] * dot_count,
        "gaze_results": [None] * dot_count,
        # Attempts used per index (see GAZE_MAX_ATTEMPTS_PER_STEP).
        "gaze_attempts": [0] * dot_count,
        # True between a reveal and the one verify allowed against it.
        "gaze_awaiting_verify": [False] * dot_count,
        # Mean face encoding of each PASSED step's frames, for the join's
        # same-person check across steps. Only set for join gaze sessions.
        "gaze_step_encodings": [None] * dot_count,
        "dead_reason": None,
    }
    with _GAZE_SESSION_CLAIM_LOCK:
        SESSIONS[session_id] = session
    return session_id, session


def is_gaze_session(session):
    return bool(session) and session.get("kind") == "gaze"


def reveal_gaze(session_id, index):
    """Late-reveal the target for `index`, resolved/stored server-side.

    Replay resistance: every reveal for an index that hasn't PASSED yet
    picks a FRESH random target from GAZE_TARGET_POOL, excluding whatever
    position was immediately previously revealed for that same index — so
    a failed dot's retry never shows the exact same spot twice, closing
    the hole where an attacker who fails once could just learn/replay a
    fixed position. Once the index has passed, its position is fixed in
    history: further reveal_gaze() calls for it (e.g. a stale client
    re-fetch) just return the already-recorded target rather than
    re-rolling a dot the user has already satisfied.

    Each re-rolling reveal is one attempt (GAZE_MAX_ATTEMPTS_PER_STEP per
    index). Asking for one more than that kills the session.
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
                "GAZE_REVEAL session=%s index=%d result=REFUSED "
                "error=gaze_session_dead dead_reason=%s",
                tag, index, dead_reason,
            )
            return {
                "x": None,
                "y": None,
                "revealed_at": None,
                "error": "gaze_session_dead",
                "dead_reason": dead_reason,
            }

        results = session["gaze_results"]
        if any(result is not True for result in results[:index]):
            return {
                "x": None,
                "y": None,
                "revealed_at": None,
                "error": "challenge_order_required",
            }
        attempts = _gaze_list(session, "gaze_attempts")
        awaiting = _gaze_list(session, "gaze_awaiting_verify")
        if results[index]:
            # Already passed — position is fixed in history, don't re-roll it
            # and don't charge an attempt for a stale client re-fetch.
            target_x, target_y = last_targets[index]
        else:
            if attempts[index] >= GAZE_MAX_ATTEMPTS_PER_STEP:
                session["dead_reason"] = "attempts_exhausted"
                GAZE_LOGGER.info(
                    "GAZE_REVEAL session=%s index=%d attempt=%d/%d "
                    "result=REFUSED error=gaze_attempts_exhausted",
                    tag, index, attempts[index] + 1, GAZE_MAX_ATTEMPTS_PER_STEP,
                )
                return {
                    "x": None,
                    "y": None,
                    "revealed_at": None,
                    "error": "gaze_attempts_exhausted",
                    "dead_reason": "attempts_exhausted",
                }
            attempts[index] += 1
            awaiting[index] = True
            previous = last_targets[index]
            choices = [t for t in GAZE_TARGET_POOL if t != previous] or list(GAZE_TARGET_POOL)
            target_x, target_y = random.choice(choices)
            last_targets[index] = (target_x, target_y)

        revealed_at = time.time() * 1000
        session["gaze_revealed_at"][index] = revealed_at
        attempt = attempts[index]

    GAZE_LOGGER.info(
        "GAZE_REVEAL session=%s index=%d attempt=%d/%d target=(%.1f,%.1f)",
        tag, index, attempt, GAZE_MAX_ATTEMPTS_PER_STEP, target_x, target_y,
    )
    return {
        "x": target_x,
        "y": target_y,
        "revealed_at": revealed_at,
        "attempt": attempt,
        "max_attempts": GAZE_MAX_ATTEMPTS_PER_STEP,
    }


def begin_gaze_verify(session, index):
    """Consume the one verify the latest reveal of `index` allows.

    Returns (attempt_number, None) or (None, error). A verify with no
    outstanding reveal is refused, so a client can no longer re-post frames
    against the same revealed target over and over.
    """
    with _GAZE_SESSION_CLAIM_LOCK:
        if session.get("dead_reason") is not None:
            return None, "gaze_session_dead"
        attempts = _gaze_list(session, "gaze_attempts")
        awaiting = _gaze_list(session, "gaze_awaiting_verify")
        if not 0 <= index < len(awaiting):
            return None, "invalid_index"
        if not awaiting[index]:
            if attempts[index] >= GAZE_MAX_ATTEMPTS_PER_STEP:
                session["dead_reason"] = "attempts_exhausted"
                return None, "gaze_attempts_exhausted"
            return None, "not_revealed"
        awaiting[index] = False
        return attempts[index], None


def record_gaze_result(session, index, passed, step_encoding=None):
    """Store the pass/fail outcome for one dot.

    `step_encoding` is the mean face encoding of the step's frames; it is
    kept only for a pass. A failure that uses the index's last attempt kills
    the session. Returns the session's dead_reason (None while alive).
    """
    with _GAZE_SESSION_CLAIM_LOCK:
        results = session.get("gaze_results")
        if results is not None and 0 <= index < len(results):
            result = bool(passed)
            results[index] = result
            verified_at = session.setdefault(
                "gaze_verified_at",
                [None] * len(results),
            )
            if len(verified_at) == len(results):
                verified_at[index] = time.time() * 1000 if result else None
            step_encodings = _gaze_list(session, "gaze_step_encodings")
            step_encodings[index] = (
                [float(value) for value in step_encoding]
                if result and step_encoding is not None
                else None
            )
            attempts = _gaze_list(session, "gaze_attempts")
            if (
                not result
                and attempts[index] >= GAZE_MAX_ATTEMPTS_PER_STEP
                and session.get("dead_reason") is None
            ):
                session["dead_reason"] = "attempts_exhausted"
        return session.get("dead_reason")


def add_gaze_identity_job(session, job):
    """Remember a background face check started for this gaze session."""
    with _GAZE_SESSION_CLAIM_LOCK:
        session.setdefault("gaze_identity_jobs", []).append(job)


def gaze_identity_jobs(session):
    with _GAZE_SESSION_CLAIM_LOCK:
        return list(session.get("gaze_identity_jobs") or [])


def store_gaze_step_encoding(session, index, encoding, max_distance, store):
    """Atomically check a step's mean face encoding against every other
    finished step, then (when `store`, i.e. the attempt passed) keep it.

    Steps finish in the background in any order; whichever of two steps
    finishes second compares itself with the first, so every pair is
    checked. A distance at or beyond `max_distance` kills the session.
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
        if store and 0 <= index < len(results) and results[index] is True:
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
