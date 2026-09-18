"""Escalation state machine for live call monitoring.

Feeds score_frame() results (see ml_signals.py) over time and tracks a
green / yellow / red state:

  - score >= HIGH_THRESHOLD                    -> green
  - LOW_THRESHOLD <= score < HIGH_THRESHOLD     -> yellow, challenge requested
  - score < LOW_THRESHOLD                       -> red
  - a failed or absent challenge response from yellow -> red
  - a passed challenge response from yellow     -> green

Pure Python, no camera/network involved — fully unit-testable with fake
score dicts.
"""

GREEN = "green"
YELLOW = "yellow"
RED = "red"

HIGH_THRESHOLD = 0.85
LOW_THRESHOLD = 0.60


class EscalationTracker:
    def __init__(self):
        self.state = GREEN
        self.challenge_pending = False
        self.last_challenge_at = None

    def feed_score(self, result):
        """Feed one score_frame()-shaped result. Returns the new state.

        Sets self.challenge_pending = True the moment the state transitions
        INTO yellow (a challenge should be emitted); it stays pending until
        challenge_response() resolves it, or the score drops straight to red.
        """
        score = result.get("score", 0.0)

        if score >= HIGH_THRESHOLD:
            new_state = GREEN
        elif score >= LOW_THRESHOLD:
            new_state = YELLOW
        else:
            new_state = RED

        if new_state == YELLOW and self.state != YELLOW:
            self.challenge_pending = True
        elif new_state == RED:
            self.challenge_pending = False
        elif new_state == GREEN:
            self.challenge_pending = False

        self.state = new_state
        return self.state

    def challenge_response(self, passed):
        """Resolve a pending (or not) challenge. Returns the new state.

        A passed challenge from yellow returns to green. A failed or
        effectively-absent (passed=False) response sends state to red.
        Only meaningful from yellow; calling it from green/red is a no-op
        for green (nothing pending) but still allowed to force red.
        """
        if self.state == YELLOW:
            if passed:
                self.state = GREEN
            else:
                self.state = RED
            self.challenge_pending = False
        elif not passed:
            self.state = RED
            self.challenge_pending = False

        return self.state
