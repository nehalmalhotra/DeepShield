import time

from backend.validators.landmarkUtils import (
    getEAR,
    getMAR,
    getYaw,
    getPitch,
    getEyebrowRaise,
    getMouthOpening,
    getFaceSize,
    isBlinkTransition,
)

from backend.validators.thresholds import THRESHOLDS

from backend.validators.promptMapping import (
    PROMPT_STEPS,
    SIMULTANEOUS_PROMPTS,
    TIME_BASED_PROMPTS,
)

from backend.validators.actionChecks import (
    checkActionCondition,
)


class LivenessEngine:

    def __init__(self):

        self.frame_count = 0

        self.start_time = None

        self.blink_count = 0

        self.prev_ear = 1.0

        self.face_baseline_size = None

        self.max_mar = 0

    # =====================================================
    # RESET
    # =====================================================

    def reset(self):

        self.frame_count = 0

        self.start_time = None

        self.blink_count = 0

        self.prev_ear = 1.0

        self.face_baseline_size = None

        self.max_mar = 0

    # =====================================================
    # MAIN VALIDATION
    # =====================================================

    def validate_prompt(
        self,
        prompt,
        landmarks_sequence
    ):

        self.reset()

        # ---------------------------------------------
        # TIME BASED
        # ---------------------------------------------

        if prompt in TIME_BASED_PROMPTS:

            return self._validate_time_based(
                prompt,
                landmarks_sequence
            )

        # ---------------------------------------------
        # SIMULTANEOUS
        # ---------------------------------------------

        elif prompt in SIMULTANEOUS_PROMPTS:

            return self._validate_simultaneous(
                prompt,
                landmarks_sequence
            )

        # ---------------------------------------------
        # SEQUENTIAL
        # ---------------------------------------------

        else:

            return self._validate_sequential(
                prompt,
                landmarks_sequence
            )

    # =====================================================
    # SEQUENTIAL
    # =====================================================

    def _validate_sequential(
        self,
        prompt,
        landmarks_sequence
    ):

        if prompt not in PROMPT_STEPS:
            return False

        steps = PROMPT_STEPS[prompt]

        current_step = 0

        required_frames = THRESHOLDS[prompt].get(
            "frames",
            10
        )

        consecutive = 0

        for lm in landmarks_sequence:

            action = steps[current_step]

            condition_met = checkActionCondition(
                action,
                lm
            )

            if condition_met:

                consecutive += 1

            else:

                consecutive = 0

            # Step completed
            if consecutive >= required_frames:

                current_step += 1

                consecutive = 0

                # All steps completed
                if current_step >= len(steps):

                    return True

        return False

    # =====================================================
    # SIMULTANEOUS
    # =====================================================

    def _validate_simultaneous(
        self,
        prompt,
        landmarks_sequence
    ):

        required_frames = THRESHOLDS[prompt].get(
            "frames",
            10
        )

        consecutive = 0

        for lm in landmarks_sequence:

            both_met = False

            # -----------------------------------------

            if prompt == "nod_smile_together":

                both_met = (
                    getPitch(lm) > 0.06 and
                    getMAR(lm) > 0.12
                )

            elif prompt == "blink_smile_together":

                both_met = (
                    getEAR(lm) < 0.018 and
                    getMAR(lm) > 0.12
                )

            elif prompt == "raise_eyebrows_smile_together":

                both_met = (
                    getEyebrowRaise(lm) > 0.035 and
                    getMAR(lm) > 0.12
                )

            elif prompt == "nod_open_mouth_together":

                both_met = (
                    getPitch(lm) > 0.06 and
                    getMouthOpening(lm) > 0.025
                )

            elif prompt == "blink_open_mouth_together":

                both_met = (
                    getEAR(lm) < 0.018 and
                    getMouthOpening(lm) > 0.025
                )

            elif prompt == "raise_eyebrows_open_mouth_together":

                both_met = (
                    getEyebrowRaise(lm) > 0.035 and
                    getMouthOpening(lm) > 0.025
                )

            elif prompt == "blink_raise_eyebrows_together":

                both_met = (
                    getEAR(lm) < 0.018 and
                    getEyebrowRaise(lm) > 0.035
                )

            # -----------------------------------------

            if both_met:

                consecutive += 1

            else:

                consecutive = 0

            if consecutive >= required_frames:

                return True

        return False

    # =====================================================
    # TIME BASED
    # =====================================================

    def _validate_time_based(
        self,
        prompt,
        landmarks_sequence
    ):

        config = THRESHOLDS[prompt]

        self.start_time = time.time()

        for lm in landmarks_sequence:

            elapsed_ms = (
                time.time() - self.start_time
            ) * 1000

            # -----------------------------------------
            # smile_hold_2sec
            # -----------------------------------------

            if prompt == "smile_hold_2sec":

                mar = getMAR(lm)

                if mar > config["mar"]:

                    if elapsed_ms >= config["duration"]:

                        return True

                else:

                    self.start_time = time.time()

            # -----------------------------------------
            # blink_hold_3sec
            # -----------------------------------------

            elif prompt == "blink_hold_3sec":

                ear = getEAR(lm)

                if ear < config["ear"]:

                    if elapsed_ms >= config["duration"]:

                        return True

                else:

                    self.start_time = time.time()

            # -----------------------------------------
            # move_closer
            # -----------------------------------------

            elif prompt == "move_closer":

                current_size = getFaceSize(lm)

                if self.face_baseline_size is None:

                    self.face_baseline_size = current_size

                increase = (
                    current_size -
                    self.face_baseline_size
                ) / self.face_baseline_size

                if increase >= config["sizeIncrease"]:

                    return True

            # -----------------------------------------
            # continuous_blink_5sec
            # -----------------------------------------

            elif prompt == "continuous_blink_5sec":

                current_ear = getEAR(lm)

                if isBlinkTransition(
                    current_ear,
                    self.prev_ear
                ):

                    self.blink_count += 1

                self.prev_ear = current_ear

                if (
                    self.blink_count >=
                    config["minBlinks"]
                ):

                    return True

            # -----------------------------------------
            # slow_smile
            # -----------------------------------------

            elif prompt == "slow_smile":

                mar = getMAR(lm)

                self.max_mar = max(
                    self.max_mar,
                    mar
                )

                if (
                    elapsed_ms >= config["duration"]
                    and
                    self.max_mar > config["mar"]
                ):

                    return True

        return False