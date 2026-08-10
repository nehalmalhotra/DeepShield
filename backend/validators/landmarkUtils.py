import math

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


def isBlinkTransition(
    currentEAR,
    prevEAR,
    threshold=0.018
):

    return (
        prevEAR > threshold and
        currentEAR < threshold
    )
