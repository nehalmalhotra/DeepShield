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

    elif action == "turn_left":
        # positive yaw = user turned to their own right (see landmarkUtils.getYaw)
        # turn_left threshold is negative → user's left
        return (
            getYaw(lm) <
            THRESHOLDS["blink_turn_left"]["yaw"]
        )

    elif action == "turn_right":
        # turn_right threshold is positive → user's right
        return (
            getYaw(lm) >
            THRESHOLDS["blink_turn_right"]["yaw"]
        )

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