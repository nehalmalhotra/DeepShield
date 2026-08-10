from validators.landmarkUtils import (
    getEAR,
    getMAR,
    getYaw,
    getPitch,
    getEyebrowRaise,
    getMouthOpening,
)

from validators.thresholds import THRESHOLDS


def checkActionCondition(action, lm):

    if action == "blink":

        return (
            getEAR(lm) <
            THRESHOLDS["blink_smile"]["ear"]
        )

    elif action == "smile":

        return (
            getMAR(lm) >
            THRESHOLDS["blink_smile"]["mar"]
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

        return (
            getEyebrowRaise(lm) >
            THRESHOLDS[
                "raise_eyebrows_left"
            ]["raise"]
        )

    elif action == "open_mouth":

        return (
            getMouthOpening(lm) >
            THRESHOLDS[
                "open_mouth_blink"
            ]["opening"]
        )

    return False