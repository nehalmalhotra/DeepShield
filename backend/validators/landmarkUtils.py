import math

from validators.thresholds import BLINK_EAR_THRESHOLD, FRONTAL_YAW_MAX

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

    leftV = abs(
        lm[LM["LEFT_EYE_TOP"]].y -
        lm[LM["LEFT_EYE_BOT"]].y
    )

    rightV = abs(
        lm[LM["RIGHT_EYE_TOP"]].y -
        lm[LM["RIGHT_EYE_BOT"]].y
    )

    return (leftV + rightV) / 2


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

    def __init__(self, threshold=BLINK_EAR_THRESHOLD):
        self.threshold = threshold
        self.state = self.STATE_OPEN

    def reset(self):
        self.state = self.STATE_OPEN

    def feed(self, ear):
        """Feed the next frame's EAR. Returns True exactly on the frame
        that completes a full blink cycle (the reopening)."""
        if self.state == self.STATE_OPEN and ear < self.threshold:
            self.state = self.STATE_CLOSED
            return False

        if self.state == self.STATE_CLOSED and ear >= self.threshold:
            self.state = self.STATE_OPEN
            return True

        return False
