from validators.landmarkUtils import (
    BlinkCycleDetector,
    getEAR,
    getSmileRatio,
    getPitch,
    getEyebrowRaise,
    getMouthOpening,
    getFaceSize,
    isFrontal,
)

from validators.thresholds import THRESHOLDS, NEUTRAL_BASELINE_FRAMES, SMILE_RATIO_DELTA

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

        self.face_baseline_size = None

        self.max_smile_delta = 0

        self.blink_detector = BlinkCycleDetector()

        self.neutral_smile_ratio = 0.0

    # =====================================================
    # RESET
    # =====================================================

    def reset(self):

        self.frame_count = 0

        self.blink_count = 0

        self.face_baseline_size = None

        self.max_smile_delta = 0

        self.blink_detector = BlinkCycleDetector()

        self.neutral_smile_ratio = 0.0

    def _compute_neutral_smile_ratio(self, landmarks_sequence):
        """Average smile ratio over the first NEUTRAL_BASELINE_FRAMES
        frames of the sequence, establishing the per-attempt "resting
        expression" that smile detection is judged relative to."""
        if not landmarks_sequence:
            return 0.0

        n = min(NEUTRAL_BASELINE_FRAMES, len(landmarks_sequence))
        return sum(getSmileRatio(lm) for lm in landmarks_sequence[:n]) / n

    def _is_smiling(self, lm):
        """Smile = frontal frame + mouth-width ratio risen enough above
        this attempt's neutral baseline (see _compute_neutral_smile_ratio)."""
        if not isFrontal(lm):
            return False
        return (getSmileRatio(lm) - self.neutral_smile_ratio) > SMILE_RATIO_DELTA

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

        # Neutral baseline for smile detection — computed once per attempt
        # so every branch below (sequential/simultaneous/time-based) judges
        # "smiling" relative to this attempt's own resting expression.
        self.neutral_smile_ratio = self._compute_neutral_smile_ratio(landmarks_sequence)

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

        for lm in landmarks_sequence:

            action = steps[current_step]

            # ─── Blink requires a full open->closed->open cycle, not just
            # the closing edge, so a single noisy low-EAR frame can't be
            # counted as a blink on its own. ───
            if action == "blink":

                if self.blink_detector.feed(getEAR(lm)):
                    # Full blink cycle completed — advance to next step
                    current_step += 1
                    consecutive = 0
                    if current_step >= len(steps):
                        return True

            else:
                # All other actions use consecutive-frames mechanism
                condition_met = checkActionCondition(
                    action,
                    lm,
                    self.neutral_smile_ratio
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

            # Expression components (smile / eyebrow-raise / mouth-opening)
            # are gated to roughly frontal frames via _is_smiling() /
            # isFrontal() below — head rotation corrupts those ratios.
            # blink (EAR) and nod (pitch) are not expression checks and
            # aren't gated.

            if prompt == "nod_smile_together":

                both_met = (
                    getPitch(lm) > 0.06 and
                    self._is_smiling(lm)
                )

            elif prompt == "blink_smile_together":

                both_met = (
                    getEAR(lm) < 0.018 and
                    self._is_smiling(lm)
                )

            elif prompt == "raise_eyebrows_smile_together":

                both_met = (
                    isFrontal(lm) and
                    getEyebrowRaise(lm) > 0.035 and
                    self._is_smiling(lm)
                )

            elif prompt == "nod_open_mouth_together":

                both_met = (
                    getPitch(lm) > 0.06 and
                    isFrontal(lm) and
                    getMouthOpening(lm) > 0.025
                )

            elif prompt == "blink_open_mouth_together":

                both_met = (
                    getEAR(lm) < 0.018 and
                    isFrontal(lm) and
                    getMouthOpening(lm) > 0.025
                )

            elif prompt == "raise_eyebrows_open_mouth_together":

                both_met = (
                    isFrontal(lm) and
                    getEyebrowRaise(lm) > 0.035 and
                    getMouthOpening(lm) > 0.025
                )

            elif prompt == "blink_raise_eyebrows_together":

                both_met = (
                    getEAR(lm) < 0.018 and
                    isFrontal(lm) and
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

                if self._is_smiling(lm):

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

                # Full open->closed->open cycle per blink, not just the
                # closing edge — a single noisy low-EAR frame can't inflate
                # the count.
                if self.blink_detector.feed(getEAR(lm)):

                    self.blink_count += 1

                if (
                    self.blink_count >=
                    config["minBlinks"]
                ):

                    return True

            # -----------------------------------------
            # slow_smile
            # -----------------------------------------

            elif prompt == "slow_smile":

                if isFrontal(lm):

                    smile_delta = getSmileRatio(lm) - self.neutral_smile_ratio

                    self.max_smile_delta = max(
                        self.max_smile_delta,
                        smile_delta
                    )

                # elapsed from first frame
                elapsed_ms = ts - ts_sequence[0]

                if (
                    elapsed_ms >= config["duration"]
                    and
                    self.max_smile_delta > SMILE_RATIO_DELTA
                ):

                    return True

        return False
