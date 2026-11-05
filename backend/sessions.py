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
import random
import time
from uuid import uuid4

SESSION_TIMEOUT_SECONDS = 600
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


class SessionOwnershipError(Exception):
    pass


def evict_expired_sessions():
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
        "phone": phone,
        "prompts": selected,
        "created": time.time(),
        "monitor_encodings": [],
        "prompt_results": [],
        "reveal_params": [None] * prompt_count,
        "last_monitor_ts": None,
        "continuity_broken": False,
        "identity_inconsistent": False,
    }
    SESSIONS[session_id] = session
    return session_id, session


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


def check_monitor_continuity(session, timestamps, face_present_flags):
    """Update session continuity flag from a batch of monitor frames.

    timestamps: list of ms (float) or None, one per monitor frame.
    face_present_flags: list of bool, one per monitor frame (landmarks found).
    """
    consecutive_no_face = 0

    for i, present in enumerate(face_present_flags):
        ts = timestamps[i] if i < len(timestamps) else None

        if ts is not None and session["last_monitor_ts"] is not None:
            gap = ts - session["last_monitor_ts"]
            if gap > CONTINUITY_GAP_MS:
                session["continuity_broken"] = True

        if ts is not None:
            session["last_monitor_ts"] = ts

        if present:
            consecutive_no_face = 0
        else:
            consecutive_no_face += 1

        if consecutive_no_face >= CONTINUITY_MAX_CONSECUTIVE_NO_FACE:
            session["continuity_broken"] = True


def l2_distance(a, b):
    """Simple L2 distance between two equal-length encoding vectors."""
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


def check_identity_consistency(session):
    """Update session identity flag from max pairwise distance across
    all stored monitor_encodings (from ml_signals.compute_encoding)."""
    encs = [e for e in session["monitor_encodings"] if e is not None]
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


def record_prompt_result(session, prompt, ok, reaction_ms=None):
    if session is None:
        return
    session["prompt_results"].append({
        "prompt": prompt,
        "ok": ok,
        "reaction_ms": reaction_ms,
    })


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
    dot_count = min(dot_count, len(GAZE_TARGET_POOL))

    session_id = uuid4().hex
    session = {
        "kind": "gaze",
        "phone": phone,
        "created": time.time(),
        "dot_count": dot_count,
        "last_revealed_target": [None] * dot_count,
        "gaze_revealed_at": [None] * dot_count,
        "gaze_results": [None] * dot_count,
    }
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
    """
    session = SESSIONS.get(session_id)
    if not is_gaze_session(session):
        return {"x": None, "y": None, "revealed_at": None, "error": "invalid_session"}

    if is_expired(session):
        return {"x": None, "y": None, "revealed_at": None, "error": "session_expired"}

    last_targets = session["last_revealed_target"]
    if index < 0 or index >= len(last_targets):
        return {"x": None, "y": None, "revealed_at": None, "error": "invalid_index"}

    results = session["gaze_results"]
    if results[index]:
        # Already passed — position is fixed in history, don't re-roll it.
        target_x, target_y = last_targets[index]
    else:
        previous = last_targets[index]
        choices = [t for t in GAZE_TARGET_POOL if t != previous] or list(GAZE_TARGET_POOL)
        target_x, target_y = random.choice(choices)
        last_targets[index] = (target_x, target_y)

    revealed_at = time.time() * 1000
    session["gaze_revealed_at"][index] = revealed_at

    return {"x": target_x, "y": target_y, "revealed_at": revealed_at}


def record_gaze_result(session, index, passed):
    """Store the pass/fail outcome for one dot."""
    results = session.get("gaze_results")
    if results is not None and 0 <= index < len(results):
        results[index] = bool(passed)


def gaze_step_passed(session):
    """The gaze step as a whole passes only once every dot has been
    verified, and every one of them passed."""
    results = session.get("gaze_results") if session else None
    if not results or any(r is None for r in results):
        return False
    return all(results)
