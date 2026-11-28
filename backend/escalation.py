"""State for optional visual detection scores; challenges are separate."""

import math
GREEN = "green"
YELLOW = "yellow"
RED = "red"
UNKNOWN = "unknown"

HIGH_THRESHOLD = 0.85
LOW_THRESHOLD = 0.60


class EscalationTracker:
    def __init__(self):
        self.state = UNKNOWN

    def feed_score(self, result):
        """Accept only a validated detector result; unavailable stays unknown."""
        if not isinstance(result, dict) or result.get("status") != "available":
            self.state = UNKNOWN
            return self.state
        score = result.get("score")
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(float(score))
        ):
            self.state = UNKNOWN
            return self.state

        if score >= HIGH_THRESHOLD:
            self.state = GREEN
        elif score >= LOW_THRESHOLD:
            self.state = YELLOW
        else:
            self.state = RED
        return self.state
