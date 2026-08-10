from validators.landmarkUtils import (
    getEAR,
    getMAR,
    getYaw,
    getPitch,
    getEyebrowRaise,
    getMouthOpening,
    getFaceSize,
    isBlinkTransition,
)

from validators.thresholds import THRESHOLDS

from validators.promptMapping import (
    PROMPT_STEPS,
    SIMULTANEOUS_PROMPTS,
    TIME_BASED_PROMPTS,
)

from validators.actionChecks import (
    checkActionCondition,
)


class LivenessEngine:

    def __init__(self):

        self.frame_count = 0

        self.blink_count = 0

        self.prev_ear = 1.0

        self.face_baseline_size = None

        self.max_mar = 0

    # =====================================================
    # RESET
    # =====================================================

    def reset(self):

        self.frame_count = 0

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
        landmarks_sequence,
        ts_sequence=None
    ):

        self.reset()

        # Synthesize timestamps if not provided or length-mismatched
        if ts_sequence is None or len(ts_sequence) != len(landmarks_sequence):
            ts_sequence = [i * 150 for i in range(len(landmarks_sequence))]

        # ---------------------------------------------
        # TIME BASED
        # ---------------------------------------------

        if prompt in TIME_BASED_PROMPTS:

            return self._validate_time_based(
                prompt,
                landmarks_sequence,
                ts_sequence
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

        # Track prev_ear for blink-transition detection within this method
        seq_prev_ear = 1.0

        for lm in landmarks_sequence:

            action = steps[current_step]

            # ─── Blink uses transition detection, not consecutive frames ───
            if action == "blink":

                current_ear = getEAR(lm)

                if isBlinkTransition(current_ear, seq_prev_ear):
                    # Blink detected — advance to next step immediately
                    current_step += 1
                    consecutive = 0
                    if current_step >= len(steps):
                        return True

                seq_prev_ear = current_ear

            else:
                # All other actions use consecutive-frames mechanism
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

                # Still track EAR for upcoming blink steps
                seq_prev_ear = getEAR(lm)

        return False

    # =====================================================
    # SIMULTANEOUS
    # =====================================================

    def _validate_simultaneous(
        self,
        prompt,
        landmarks_sequence
    ):
        # NOTE: For simultaneous prompts involving blink (e.g. blink_smile_together),
        # we keep the existing consecutive-frames approach because both conditions
        # must be true AT THE SAME TIME for N consecutive frames. Transition-based
        # detection doesn't apply cleanly here since it's a point-in-time event.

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
        landmarks_sequence,
        ts_sequence
    ):

        config = THRESHOLDS[prompt]

        hold_start = None

        for lm, ts in zip(landmarks_sequence, ts_sequence):

            # -----------------------------------------
            # smile_hold_2sec
            # -----------------------------------------

            if prompt == "smile_hold_2sec":

                mar = getMAR(lm)

                if mar > config["mar"]:

                    if hold_start is None:
                        hold_start = ts

                    elapsed_ms = ts - hold_start

                    if elapsed_ms >= config["duration"]:

                        return True

                else:

                    hold_start = None

            # -----------------------------------------
            # blink_hold_3sec
            # -----------------------------------------

            elif prompt == "blink_hold_3sec":

                ear = getEAR(lm)

                if ear < config["ear"]:

                    if hold_start is None:
                        hold_start = ts

                    elapsed_ms = ts - hold_start

                    if elapsed_ms >= config["duration"]:

                        return True

                else:

                    hold_start = None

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

                # elapsed from first frame
                elapsed_ms = ts - ts_sequence[0]

                if (
                    elapsed_ms >= config["duration"]
                    and
                    self.max_mar > config["mar"]
                ):

                    return True

        return False
