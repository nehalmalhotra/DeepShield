from validators.landmarkUtils import (
    getEAR,
    getSmileRatio,
    getYaw,
    getPitch,
    getEyebrowRaise,
    getMouthOpening,
    isFrontal,
)

from validators.thresholds import THRESHOLDS, SMILE_RATIO_DELTA


def checkActionCondition(action, lm, neutral_smile_ratio=0.0):
    """neutral_smile_ratio: the per-sequence neutral baseline (see
    LivenessEngine._compute_neutral_smile_ratio) that "smile" is judged
    relative to — not used by any other action.
    """

    if action == "blink":
        # Dead path in practice: LivenessEngine's sequential validator
        # handles "blink" itself via BlinkCycleDetector (a full
        # open->closed->open cycle), never routing it through here. Kept
        # for completeness/defensiveness.
        return (
            getEAR(lm) <
            THRESHOLDS["blink_smile"]["ear"]
        )

    elif action == "smile":
        # Face-width-normalized mouth-width ratio relative to a neutral
        # baseline, gated to roughly frontal frames — NOT a flat MAR
        # threshold, which can't distinguish a smile from an open mouth.
        if not isFrontal(lm):
            return False

        return (
            getSmileRatio(lm) - neutral_smile_ratio >
            SMILE_RATIO_DELTA
        )

    elif action in {"turn_left", "turn_right"}:
        threshold = min(
            abs(THRESHOLDS["blink_turn_left"]["yaw"]),
            abs(THRESHOLDS["blink_turn_right"]["yaw"]),
        )
        return abs(getYaw(lm)) > threshold

    elif action == "nod":

        return (
            getPitch(lm) >
            THRESHOLDS["blink_nod"]["pitch"]
        )

    elif action == "raise_eyebrows":

        if not isFrontal(lm):
            return False

        return (
            getEyebrowRaise(lm) >
            THRESHOLDS[
                "raise_eyebrows_left"
            ]["raise"]
        )

    elif action == "open_mouth":

        if not isFrontal(lm):
            return False

        return (
            getMouthOpening(lm) >
            THRESHOLDS[
                "open_mouth_blink"
            ]["opening"]
        )

    return False