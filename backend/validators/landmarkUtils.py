import math

from validators.thresholds import BLINK_EAR_THRESHOLD, FRONTAL_YAW_MAX

LEFT_EYE_EAR_POINTS = (33, 160, 158, 133, 153, 144)
RIGHT_EYE_EAR_POINTS = (362, 385, 387, 263, 373, 380)

LM = {
    "LEFT_EYE_TOP": 159,
    "LEFT_EYE_BOT": 145,

    "RIGHT_EYE_TOP": 386,
    "RIGHT_EYE_BOT": 374,

    "LEFT_EYEBROW_INNER": 107,
    "RIGHT_EYEBROW_INNER": 336,

    "MOUTH_LEFT": 61,
    "MOUTH_RIGHT": 291,

    "UPPER_LIP": 13,
    "LOWER_LIP": 14,

    "NOSE_TIP": 1,

    "LEFT_CHEEK": 234,
    "RIGHT_CHEEK": 454,

    "FOREHEAD": 10,
    "CHIN": 152,
}


def getEAR(lm):
    """Return the legacy vertical eye-gap signal used by liveness decisions."""
    leftV = abs(
        lm[LM["LEFT_EYE_TOP"]].y -
        lm[LM["LEFT_EYE_BOT"]].y
    )

    rightV = abs(
        lm[LM["RIGHT_EYE_TOP"]].y -
        lm[LM["RIGHT_EYE_BOT"]].y
    )

    return (leftV + rightV) / 2


def _point_distance(lm, first_idx, second_idx):
    first, second = lm[first_idx], lm[second_idx]
    return math.hypot(first.x - second.x, first.y - second.y)


def _eye_aspect_ratio(lm, eye_points):
    outer, upper_outer, upper_inner, inner, lower_inner, lower_outer = eye_points
    horizontal = _point_distance(lm, outer, inner)
    if horizontal <= 0:
        raise ValueError("eye_width_must_be_positive")

    vertical_outer = _point_distance(lm, upper_outer, lower_outer)
    vertical_inner = _point_distance(lm, upper_inner, lower_inner)
    return (vertical_outer + vertical_inner) / (2.0 * horizontal)


def getNormalizedEAR(lm):
    """Compute standard six-point EAR, normalized by each eye's width.

    This feature-extraction helper is deliberately separate from getEAR(),
    whose vertical-gap units are still used by existing liveness thresholds.
    """
    left_ear = _eye_aspect_ratio(lm, LEFT_EYE_EAR_POINTS)
    right_ear = _eye_aspect_ratio(lm, RIGHT_EYE_EAR_POINTS)
    return (left_ear + right_ear) / 2.0


def getMAR(lm):

    mouthW = abs(
        lm[LM["MOUTH_LEFT"]].x -
        lm[LM["MOUTH_RIGHT"]].x
    )

    mouthH = abs(
        lm[LM["UPPER_LIP"]].y -
        lm[LM["LOWER_LIP"]].y
    )

    if mouthW == 0:
        return 0

    return mouthH / mouthW


def getYaw(lm):
    # Convention (unmirrored frame):
    # positive yaw = user turned to their own right
    #   (nose shifts LEFT in image → x decreases → raw ratio is negative,
    #    so we negate to get positive = user's right)
    # negative yaw = user turned to their own left

    mid = (
        lm[LM["LEFT_CHEEK"]].x +
        lm[LM["RIGHT_CHEEK"]].x
    ) / 2

    width = abs(
        lm[LM["LEFT_CHEEK"]].x -
        lm[LM["RIGHT_CHEEK"]].x
    )

    if width == 0:
        return 0

    # Negate so that positive = user's right
    return -(
        lm[LM["NOSE_TIP"]].x - mid
    ) / width


def getPitch(lm):

    mid = (
        lm[LM["FOREHEAD"]].y +
        lm[LM["CHIN"]].y
    ) / 2

    height = abs(
        lm[LM["FOREHEAD"]].y -
        lm[LM["CHIN"]].y
    )

    if height == 0:
        return 0

    return (
        lm[LM["NOSE_TIP"]].y - mid
    ) / height


def getRoll(lm):
    """Return eye-line roll in degrees; positive slopes down to image-right."""
    image_left_eye_x = (
        lm[LEFT_EYE_EAR_POINTS[0]].x + lm[LEFT_EYE_EAR_POINTS[3]].x
    ) / 2.0
    image_left_eye_y = (
        lm[LEFT_EYE_EAR_POINTS[0]].y + lm[LEFT_EYE_EAR_POINTS[3]].y
    ) / 2.0
    image_right_eye_x = (
        lm[RIGHT_EYE_EAR_POINTS[0]].x + lm[RIGHT_EYE_EAR_POINTS[3]].x
    ) / 2.0
    image_right_eye_y = (
        lm[RIGHT_EYE_EAR_POINTS[0]].y + lm[RIGHT_EYE_EAR_POINTS[3]].y
    ) / 2.0

    return math.degrees(math.atan2(
        image_right_eye_y - image_left_eye_y,
        image_right_eye_x - image_left_eye_x,
    ))


def getEyebrowRaise(lm):

    leftRaise = abs(
        lm[LM["LEFT_EYEBROW_INNER"]].y -
        lm[LM["LEFT_EYE_TOP"]].y
    )

    rightRaise = abs(
        lm[LM["RIGHT_EYEBROW_INNER"]].y -
        lm[LM["RIGHT_EYE_TOP"]].y
    )

    return (leftRaise + rightRaise) / 2


def getMouthOpening(lm):

    return abs(
        lm[LM["UPPER_LIP"]].y -
        lm[LM["LOWER_LIP"]].y
    )


def getFaceSize(lm):

    return abs(
        lm[LM["LEFT_CHEEK"]].x -
        lm[LM["RIGHT_CHEEK"]].x
    )


def getSmileRatio(lm):
    """Mouth width normalized by face (cheek-to-cheek) width.

    Smiling stretches the mouth corners outward, so this ratio increases
    with a smile — unlike getMAR() (mouth height/width), which conflates a
    smile with simply opening the mouth. Used relative to a per-sequence
    neutral baseline (see LivenessEngine), not as a flat threshold.
    """
    mouthW = abs(
        lm[LM["MOUTH_LEFT"]].x -
        lm[LM["MOUTH_RIGHT"]].x
    )

    faceW = abs(
        lm[LM["LEFT_CHEEK"]].x -
        lm[LM["RIGHT_CHEEK"]].x
    )

    if faceW == 0:
        return 0

    return mouthW / faceW


def isFrontal(lm, max_yaw=FRONTAL_YAW_MAX):
    """True if the head is roughly forward-facing (|yaw| <= max_yaw).

    Expression checks (smile/eyebrow-raise/mouth-opening) should only be
    judged on frontal frames — head rotation corrupts those ratios.
    """
    return abs(getYaw(lm)) <= max_yaw


def isBlinkTransition(
    currentEAR,
    prevEAR,
    threshold=0.018
):

    return (
        prevEAR > threshold and
        currentEAR < threshold
    )


class BlinkCycleDetector:
    """Tracks EAR over a stream of frames and reports a completed blink
    only once per full open -> closed -> open cycle (not just the closing
    edge isBlinkTransition() detects), so a single noisy low-EAR frame
    can't be counted as a blink on its own.
    """

    STATE_OPEN = "open"
    STATE_CLOSED = "closed"

    STATE_UNKNOWN = "unknown"

    def __init__(
        self,
        threshold=BLINK_EAR_THRESHOLD,
        *,
        closed_threshold=None,
        open_threshold=None,
        require_initial_open=False,
    ):
        self.threshold = threshold
        self.closed_threshold = (
            threshold if closed_threshold is None else float(closed_threshold)
        )
        self.open_threshold = (
            threshold if open_threshold is None else float(open_threshold)
        )
        if (
            not math.isfinite(self.closed_threshold)
            or not math.isfinite(self.open_threshold)
            or self.closed_threshold < 0
            or self.open_threshold < self.closed_threshold
        ):
            raise ValueError("invalid_blink_thresholds")
        self.require_initial_open = require_initial_open
        self.reset()

    def reset(self):
        self.state = (
            self.STATE_UNKNOWN if self.require_initial_open else self.STATE_OPEN
        )
        self.closed_at_ms = None
        self.last_blink_end_ms = None
        self.last_event = None

    def feed(self, ear, timestamp_ms=None):
        """Feed the next frame's EAR. Returns True exactly on the frame
        that completes a full blink cycle (the reopening)."""
        self.last_event = None
        try:
            ear = float(ear)
        except (TypeError, ValueError, OverflowError):
            self.reset()
            return False
        if not math.isfinite(ear):
            self.reset()
            return False

        if self.state == self.STATE_UNKNOWN:
            if ear >= self.open_threshold:
                self.state = self.STATE_OPEN
            return False

        if self.state == self.STATE_OPEN and ear < self.closed_threshold:
            self.state = self.STATE_CLOSED
            self.closed_at_ms = timestamp_ms
            return False

        if self.state == self.STATE_CLOSED and ear >= self.open_threshold:
            self.state = self.STATE_OPEN
            interval_ms = None
            duration_ms = None
            if timestamp_ms is not None:
                if self.closed_at_ms is not None:
                    duration_ms = timestamp_ms - self.closed_at_ms
                if self.last_blink_end_ms is not None:
                    interval_ms = timestamp_ms - self.last_blink_end_ms
                self.last_blink_end_ms = timestamp_ms
            self.last_event = {
                "start_ms": self.closed_at_ms,
                "end_ms": timestamp_ms,
                "duration_ms": duration_ms,
                "inter_blink_interval_ms": interval_ms,
            }
            self.closed_at_ms = None
            return True

        return False
