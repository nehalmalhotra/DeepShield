import logging
import os


LIVENESS_TEST_MODE = os.getenv("LIVENESS_TEST_MODE", "false").strip().lower() in {
    "1", "true", "yes", "on",
}
if LIVENESS_TEST_MODE:
    if os.getenv("APP_ENV", "").strip().lower() != "development":
        raise RuntimeError(
            "LIVENESS_TEST_MODE is only allowed when APP_ENV=development"
        )
    logging.getLogger("deepshield.liveness").warning(
        "LIVENESS_TEST_MODE is enabled: action-prompt checks are relaxed; "
        "do not use this mode with real users"
    )

# ── Shared tunable constants (calibrate these against real cameras via
# DEBUG_METRICS, not the per-action THRESHOLDS entries below) ──────────────

# How many leading frames of a captured sequence establish the "neutral"
# baseline for ratio-based checks (smile) that compare against a per-user
# resting expression instead of a flat absolute threshold.
NEUTRAL_BASELINE_FRAMES = 3

# Minimum increase in the face-width-normalized mouth-width ratio (see
# landmarkUtils.getSmileRatio) over the neutral baseline required to count
# as "smiling". Deliberately width-based, not the height/width "MAR" — MAR
# alone can't tell a smile from simply opening the mouth.
SMILE_RATIO_DELTA = 0.04

# Expression checks (smile / eyebrow-raise / mouth-opening) are only
# trusted on frames where the head is roughly forward-facing — a large yaw
# corrupts these ratios (e.g. an in-profile mouth reads narrower).
FRONTAL_YAW_MAX = 0.15

# EAR threshold for "eye closed", used by BlinkCycleDetector to detect a
# full open->closed->open blink cycle (not just the closing edge).
BLINK_EAR_THRESHOLD = 0.018


THRESHOLDS = {

    "blink_smile": {
        "ear": 0.018,
        "mar": 0.12,
        "frames": 2,
    },

    "blink_turn_left": {
        "ear": 0.018,
        "yaw": -0.08,
        "frames": 2,
    },

    "blink_turn_right": {
        "ear": 0.018,
        "yaw": 0.08,
        "frames": 2,
    },

    "blink_nod": {
        "ear": 0.018,
        "pitch": 0.06,
        "frames": 2,
    },

    "smile_turn_left": {
        "mar": 0.12,
        "yaw": -0.08,
        "frames": 2,
    },

    "smile_turn_right": {
        "mar": 0.12,
        "yaw": 0.08,
        "frames": 2,
    },

    "smile_nod": {
        "mar": 0.12,
        "pitch": 0.06,
        "frames": 2,
    },

    "nod_turn_left": {
        "pitch": 0.06,
        "yaw": -0.08,
        "frames": 2,
    },

    "nod_turn_right": {
        "pitch": 0.06,
        "yaw": 0.08,
        "frames": 2,
    },

    "raise_eyebrows_left": {
        "raise": 0.035,
        "yaw": -0.08,
        "frames": 2,
    },

    "raise_eyebrows_right": {
        "raise": 0.035,
        "yaw": 0.08,
        "frames": 2,
    },

    "raise_eyebrows_smile": {
        "raise": 0.035,
        "mar": 0.12,
        "frames": 2,
    },

    "raise_eyebrows_nod": {
        "raise": 0.035,
        "pitch": 0.06,
        "frames": 2,
    },

    "raise_eyebrows_blink": {
        "raise": 0.035,
        "ear": 0.018,
        "frames": 2,
    },

    "open_mouth_blink": {
        "opening": 0.025,
        "ear": 0.018,
        "frames": 2
    },

    "open_mouth_smile": {
        "opening": 0.025,
        "mar": 0.12,
        "frames": 2,
    },

    "open_mouth_turn_left": {
        "opening": 0.025,
        "yaw": -0.08,
        "frames": 2,
    },

    "open_mouth_turn_right": {
        "opening": 0.025,
        "yaw": 0.08,
        "frames": 2,
    },

    "open_mouth_nod": {
        "opening": 0.025,
        "pitch": 0.06,
        "frames": 2,
    },

    "nod_smile_together": {
        "pitch": 0.06,
        "mar": 0.12,
        "frames": 2,
    },

    "blink_smile_together": {
        "ear": 0.018,
        "mar": 0.12,
        "frames": 2,
    },

    "raise_eyebrows_smile_together": {
        "raise": 0.035,
        "mar": 0.12,
        "frames": 2,
    },

    "nod_open_mouth_together": {
        "pitch": 0.06,
        "opening": 0.025,
        "frames": 2,
    },

    "blink_open_mouth_together": {
        "ear": 0.018,
        "opening": 0.025,
        "frames": 2,
    },

    "raise_eyebrows_open_mouth_together": {
        "raise": 0.035,
        "opening": 0.025,
        "frames": 2,
    },

    "blink_raise_eyebrows_together": {
        "ear": 0.018,
        "raise": 0.035,
        "frames": 2,
    },

    "smile_hold_2sec": {
        "mar": 0.12,
        "duration": 2000,
    },

    "blink_hold_3sec": {
        "ear": 0.018,
        "duration": 3000,
    },

    "move_closer": {
        "sizeIncrease": 0.15,
        "duration": 5000,
    },

    "continuous_blink_5sec": {
        "minBlinks": 10,
        "duration": 5000,
    },

    "slow_smile": {
        "mar": 0.12,
        "duration": 4000,
    },
}

if LIVENESS_TEST_MODE:
    SMILE_RATIO_DELTA = 0.025
    FRONTAL_YAW_MAX = 0.22
    BLINK_EAR_THRESHOLD = 0.025

    for prompt_thresholds in THRESHOLDS.values():
        if "ear" in prompt_thresholds:
            prompt_thresholds["ear"] = 0.025
        if "opening" in prompt_thresholds:
            prompt_thresholds["opening"] = 0.018
        if "yaw" in prompt_thresholds:
            prompt_thresholds["yaw"] *= 0.6
        if "pitch" in prompt_thresholds:
            prompt_thresholds["pitch"] = 0.04
        if "raise" in prompt_thresholds:
            prompt_thresholds["raise"] = 0.025
        if "frames" in prompt_thresholds:
            prompt_thresholds["frames"] = 1
        if "sizeIncrease" in prompt_thresholds:
            prompt_thresholds["sizeIncrease"] = 0.10
        if "minBlinks" in prompt_thresholds:
            prompt_thresholds["minBlinks"] = 3