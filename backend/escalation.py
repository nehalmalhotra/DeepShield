"""Escalation state machine for live call monitoring, and every threshold
that decides a verdict -- in-call and at join -- in one place.

The tracker is fed score_frame() results (see ml_signals.py) and keeps a
green / yellow / red state. It never acts on a single frame:

  * Each frame with a face is classified as GOOD (score >= HIGH_THRESHOLD),
    DOUBT (LOW_THRESHOLD <= score < HIGH_THRESHOLD, or more than one face in
    frame) or BAD (score < LOW_THRESHOLD, or the user has no baseline), and
    goes into a sliding window of the last WINDOW_SIZE such frames.
  * A frame with no face (or an undecodable one) is ABSENT. It does not enter
    the window; instead the tracker times how long faces have been absent.
  * No frame at all for FRAME_WATCHDOG_SECONDS (the monitor socket's own
    timer, frames_stalled()) is treated exactly like no face: a client cannot
    keep a green badge by going silent.

  green  -> red     when >= TRIGGER_COUNT of the window are BAD
  green  -> yellow  when >= TRIGGER_COUNT of the window are DOUBT or BAD,
                    or no face has been seen for NO_FACE_YELLOW_SECONDS,
                    or no frame has arrived for FRAME_WATCHDOG_SECONDS
                    (a challenge is requested on entry)
  yellow -> red     when >= TRIGGER_COUNT of the window are BAD
  yellow -> green   ONLY by a passed challenge (the window is then cleared)
  yellow -> red     by a failed or timed-out regular challenge
  yellow -> yellow  by a failed or timed-out OCCLUSION challenge, when
                    OCCLUSION_FAILURE_ACTION is "yellow_flag" (else red)
  green  -> yellow  by a peer's re-check (request_recheck); not counted
                    toward the yellow-episode cap
  (start)-> yellow  a call token whose join-time occlusion check failed under
                    "yellow_flag" starts flagged yellow (join_check_failed)
  green  -> red     instead of yellow, when this would be more than
                    MAX_YELLOW_EPISODES yellow entries within
                    YELLOW_EPISODE_WINDOW_SECONDS
  red               terminal

A challenge passes only if the action was performed AND the challenge
frames match the baseline (same thresholds as join); see
api/main.py:_evaluate_challenge.

Yellow does not decay back to green on good scores: it is resolved by the
challenge it raised, so a challenge is never left outstanding while the
badge already shows green.

Pure Python, no camera/network involved — fully unit-testable with fake
score dicts and an injected clock.
"""
import time
from collections import deque

GREEN = "green"
YELLOW = "yellow"
RED = "red"

# ── Verdict thresholds (the one place) ───────────────────────────────────────
# Score bands, 0..1. ml_signals maps a dlib face distance onto this scale.
HIGH_THRESHOLD = 0.85
LOW_THRESHOLD = 0.60

# The dlib face distances that land exactly on HIGH_THRESHOLD and
# LOW_THRESHOLD. 0.60 is dlib's own same-person cutoff (also
# sessions.IDENTITY_MAX_DISTANCE); 0.50 is a stricter "confident match".
# UNCALIBRATED: neither has been measured against this project's cameras.
MATCH_DISTANCE = 0.50
MISMATCH_DISTANCE = 0.60

# Smoothing: N (TRIGGER_COUNT) of the last M (WINDOW_SIZE) face frames must
# agree before the state changes. At the room page's 2 frames/s this is
# >= 1.5 s of consistent evidence.
WINDOW_SIZE = 5
TRIGGER_COUNT = 3

# Continuous seconds with no face in frame before green turns yellow.
# Never straight to red: the challenge raised on entering yellow decides.
NO_FACE_YELLOW_SECONDS = 3.0

# Frame watchdog: seconds a monitor socket may go without receiving any
# `frame` before it is treated exactly like no face (green -> yellow, the
# usual challenge; red instead past the yellow-episode cap). Checked on the
# server's own timer, not only when a frame arrives, so a client that simply
# stops sending cannot keep its badge. The clock belongs to the call token,
# so reconnecting does not reset it.
FRAME_WATCHDOG_SECONDS = 4.0

# Join-time face match (/call/join-verify). At most JOIN_MAX_FRAMES frames
# are examined; at least JOIN_MIN_MATCHING_FRAMES must score GOOD, none may
# score BAD, and none may show more than one face.
JOIN_MAX_FRAMES = 5
JOIN_MIN_MATCHING_FRAMES = 2

# Join attempts per user (phone). Every /call/join-verify that names a gaze
# session the caller owns is an attempt, whatever its outcome. The attempt
# that brings the count within JOIN_ATTEMPT_WINDOW_SECONDS to
# JOIN_MAX_ATTEMPTS still runs; after it, further join-verify calls are
# refused (429 join_cooldown) for JOIN_COOLDOWN_SECONDS. A join that passes
# every check (gaze, face match and the occlusion prompt) clears the count.
JOIN_MAX_ATTEMPTS = 3
JOIN_ATTEMPT_WINDOW_SECONDS = 600.0
JOIN_COOLDOWN_SECONDS = 600.0

# Repeated doubt: a third entry into yellow within five minutes goes to red,
# so a look-alike cannot cycle yellow -> challenge -> green indefinitely.
MAX_YELLOW_EPISODES = 2
YELLOW_EPISODE_WINDOW_SECONDS = 300.0

# Challenge kinds. A challenge raised on entering yellow is an occlusion
# prompt (hand over part of the face, validators/occlusionChallenge.py) when
# one is available, otherwise a regular facial-action prompt.
CHALLENGE_REGULAR = "regular"
CHALLENGE_OCCLUSION = "occlusion"

# What a FAILED (or timed-out) OCCLUSION challenge does, in-call and at join.
# Regular challenges always go to red on failure; this only governs
# occlusion ones.
#
#   "yellow_flag"  stay yellow, no challenge outstanding, and flag the member
#                  to the room as "re-check failed". The next challenge comes
#                  from a peer's re-check (again an occlusion prompt, a
#                  different one, when occlusion prompts are enabled); passing
#                  it clears the flag and returns to green. Bad frames still
#                  go red as usual. At join: the member joins, badge yellow
#                  and flagged.
#   "red"          treat it like a failed regular challenge: red, token
#                  revoked. At join: the join is refused.
#
# OPEN DECISION (see docs): occlusion detection has never been measured on
# real hands/faces, so a miss may be the detector rather than an impostor.
OCCLUSION_FAILURE_YELLOW_FLAG = "yellow_flag"
OCCLUSION_FAILURE_RED = "red"
OCCLUSION_FAILURE_ACTION = OCCLUSION_FAILURE_YELLOW_FLAG

# Room-visible flag set by a yellow_flag occlusion failure.
FLAG_RECHECK_FAILED = "recheck_failed"

# Sample classes.
GOOD = "good"
DOUBT = "doubt"
BAD = "bad"
ABSENT = "absent"

# score_frame() reasons that carry no score.
REASON_NO_FACE = "no_face"
REASON_BAD_FRAME = "bad_frame"
REASON_MULTIPLE_FACES = "multiple_faces"
REASON_NO_BASELINE = "no_baseline"
# Not a score_frame() reason: the status the watchdog reports when no frame
# arrived for FRAME_WATCHDOG_SECONDS.
REASON_FRAME_TIMEOUT = "frame_timeout"


def result_reason(result):
    signals = result.get("signals") or {}
    return signals.get("reason")


def classify(result):
    """One score_frame()-shaped result -> GOOD / DOUBT / BAD / ABSENT."""
    score = result.get("score")
    if isinstance(score, (int, float)) and not isinstance(score, bool):
        if score >= HIGH_THRESHOLD:
            return GOOD
        if score >= LOW_THRESHOLD:
            return DOUBT
        return BAD

    reason = result_reason(result)
    if reason == REASON_MULTIPLE_FACES:
        return DOUBT
    if reason == REASON_NO_BASELINE:
        # Nothing to compare against means identity cannot be shown: fail
        # closed rather than letting the call sit green forever.
        return BAD
    return ABSENT


class EscalationTracker:
    def __init__(self, clock=time.monotonic):
        self.state = GREEN
        self.challenge_pending = False
        self._clock = clock
        self._window = deque(maxlen=WINDOW_SIZE)
        self._no_face_since = None
        self._yellow_entries = []
        # Set by a yellow_flag occlusion failure; cleared by a passed challenge.
        self.recheck_failed = False

    def flag(self):
        """The room-visible flag for this member, or None."""
        return FLAG_RECHECK_FAILED if self.recheck_failed else None

    def yellow_episodes(self, now=None):
        """Yellow entries within the last YELLOW_EPISODE_WINDOW_SECONDS."""
        now = self._clock() if now is None else now
        return [t for t in self._yellow_entries
                if now - t < YELLOW_EPISODE_WINDOW_SECONDS]

    def window(self):
        return list(self._window)

    def feed_score(self, result, now=None):
        """Feed one score_frame()-shaped result. Returns the new state.

        Sets self.challenge_pending = True the moment the state transitions
        INTO yellow (a challenge should be emitted); it stays pending until
        challenge_response() resolves it, or the state goes red.
        """
        if self.state == RED:
            return RED

        now = self._clock() if now is None else now
        kind = classify(result)

        if kind == ABSENT:
            if self._no_face_since is None:
                self._no_face_since = now
        else:
            self._no_face_since = None
            self._window.append(kind)

        bad = sum(1 for k in self._window if k == BAD)
        doubtful = bad + sum(1 for k in self._window if k == DOUBT)
        face_gone = (
            self._no_face_since is not None and
            now - self._no_face_since >= NO_FACE_YELLOW_SECONDS
        )

        if bad >= TRIGGER_COUNT:
            self.state = RED
            self.challenge_pending = False
        elif self.state == GREEN and (doubtful >= TRIGGER_COUNT or face_gone):
            self._enter_yellow(now)

        return self.state

    def _enter_yellow(self, now):
        """green -> yellow with a challenge owed, or -> red when this entry
        would exceed MAX_YELLOW_EPISODES within the episode window."""
        self._yellow_entries = self.yellow_episodes(now) + [now]
        if len(self._yellow_entries) > MAX_YELLOW_EPISODES:
            self.state = RED
            self.challenge_pending = False
        else:
            self.state = YELLOW
            self.challenge_pending = True

    def frames_stalled(self, now=None):
        """No frame has arrived for FRAME_WATCHDOG_SECONDS (the caller's
        timer decides that). Treated exactly like a face absent for
        NO_FACE_YELLOW_SECONDS: green -> yellow with a challenge owed, or red
        past the episode cap. Outside green it changes nothing. Returns the
        new state."""
        if self.state != GREEN:
            return self.state
        self._enter_yellow(self._clock() if now is None else now)
        return self.state

    def challenge_response(self, passed, kind=CHALLENGE_REGULAR):
        """Resolve the challenge raised by entering yellow (or by a re-check).
        Returns the new state.

        Passed -> green with a fresh window, flag cleared. A failed (or timed
        out, which callers report as passed=False) REGULAR challenge -> red.
        A failed OCCLUSION challenge follows OCCLUSION_FAILURE_ACTION.

        Outside yellow there is no challenge to resolve, so this is a no-op.
        """
        if self.state != YELLOW:
            return self.state

        if passed:
            self.state = GREEN
            self._window.clear()
            self._no_face_since = None
            self.recheck_failed = False
        elif (kind == CHALLENGE_OCCLUSION and
              OCCLUSION_FAILURE_ACTION == OCCLUSION_FAILURE_YELLOW_FLAG):
            self.recheck_failed = True
        else:
            self.state = RED
        self.challenge_pending = False
        return self.state

    def request_recheck(self):
        """A peer asked for this member to be re-checked. Returns True if a
        challenge is now owed (the caller issues it), False if not possible.

          green  -> yellow with a challenge pending. NOT counted as a yellow
                    episode: a peer pressing re-check must not be able to push
                    someone toward the episode cap.
          yellow -> a challenge pending again, if none is outstanding (e.g.
                    after a yellow_flag occlusion failure).
          red, or a challenge already pending -> False.
        """
        if self.state == RED or self.challenge_pending:
            return False
        if self.state == GREEN:
            self.state = YELLOW
        self.challenge_pending = True
        return True

    def join_check_failed(self, now=None):
        """The join-time occlusion check failed under "yellow_flag": the call
        token starts yellow, flagged "re-check failed" to the room, with no
        challenge outstanding (the next one comes from a peer's re-check).
        Counts as a yellow episode. Returns the new state."""
        now = self._clock() if now is None else now
        self._yellow_entries = self.yellow_episodes(now) + [now]
        self.state = YELLOW
        self.challenge_pending = False
        self.recheck_failed = True
        return self.state
