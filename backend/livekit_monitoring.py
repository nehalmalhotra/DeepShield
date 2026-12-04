"""Server-side LiveKit video ingestion and participant-scoped monitoring."""

import asyncio
from datetime import datetime, timedelta, timezone
import hashlib
import logging
import math
import os
import statistics
import time

import cv2
import numpy as np
from livekit import api as livekit_api
from livekit import rtc

import appearance
import cv_engine
import livekit_media
import ml_signals
import rooms
import sessions
import verification_fusion
import verification_log
from api.face_utils import (
    FACE_TEMPLATE_PROVENANCE,
    FaceEncodingError,
    validate_face_encoding,
)
from config import settings
from database.mongo import PyMongoError, users_collection
from deepfake.worker import DeepfakeInferenceWorker
from security_limits import (
    MAX_FRAME_HEIGHT,
    MAX_FRAME_PIXELS,
    MAX_FRAME_WIDTH,
    FrameProcessingBusy,
    run_bounded_frame_work,
)
from validators.behavioralBaselineLoader import (
    load_established_behavioral_baseline,
)
from validators.behavioralProfile import capture_resolution
from validators.behavioralRisk import (
    LIVE_EXCLUDED_BEHAVIORAL_FEATURES,
    assess_live_behaviour,
)
from validators.liveBaselineAdaptation import (
    ADAPTED as BASELINE_ADAPTED,
    LiveBaselineAdapter,
    condition_tolerance,
)

# uvicorn's default config gives application loggers no handler, so INFO
# lines (TRACK_RESOLUTION, FACE_RECHECK, GENCONVIT_*, BEHAVIORAL_SCORE) were
# silently dropped. Give these loggers the same stderr handler as the gaze
# and enrollment loggers.
logger = sessions.stderr_logger("deepshield.livekit_monitoring")
sessions.stderr_logger("deepshield.livekit_media")
sessions.stderr_logger("deepfake.worker")
# Frames rejected for these reasons carry no behaviour at all (nothing to
# compare): they are not fed to the live accumulator, so they neither count
# as invalid frames nor clear the rolling window, and never add deviation.
BEHAVIOR_NEUTRAL_REJECTIONS = frozenset({
    "poor_lighting", "face_not_found", "multiple_faces",
})

MAX_MONITORED_PARTICIPANTS_PER_ROOM = 8
ANALYSIS_INTERVAL_SECONDS = 0.2
TRACK_FRAME_TIMEOUT_SECONDS = 5.0
MAX_ANALYSIS_WIDTH = 640
MONITOR_IDENTITY_PREFIX = "deepshield-monitor-"

# Blink features are excluded from live deviation (not compared as 0); see
# LIVE_EXCLUDED_BEHAVIORAL_FEATURES in validators/behavioralRisk.py.
# Landmarks are normalized per axis, so EAR, MAR and roll scale with the
# frame's width/height. LiveKit publishes the camera at 16:9 while enrollment
# captures whatever the camera gives for 640x480; live landmarks are rescaled
# to the participant's stored enrollment capture resolution
# (behavioral_profile.capture_resolution). Profiles enrolled before that was
# stored fall back to 4:3, the frontend's enrollment request.
FALLBACK_ENROLLMENT_FRAME_ASPECT = 4.0 / 3.0
# No valid observation for this long means the deviation is stale.
DEVIATION_STALE_AFTER_SECONDS = 3.0
# One private tracking-mode Face Mesh per subscribed participant stream
# (patchable in tests). Enrollment and challenges keep the shared instance.
FACE_TRACKER_FACTORY = cv_engine.FaceLandmarkTracker


FACE_RECHECK_DEFAULT_SECONDS = 2.5


def _recheck_seconds():
    # DEEPSHIELD_FACE_RECHECK_INTERVAL_SECONDS; the older name
    # DEEPSHIELD_FACE_RECHECK_SECONDS is still read when the new one is unset.
    name = "DEEPSHIELD_FACE_RECHECK_INTERVAL_SECONDS"
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        name = "DEEPSHIELD_FACE_RECHECK_SECONDS"
        raw = os.getenv(name)
    if raw is None or not raw.strip():
        return FACE_RECHECK_DEFAULT_SECONDS
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"{name} must be a number") from exc
    if not math.isfinite(value) or value < 0:
        raise RuntimeError(f"{name} must be >= 0")
    return value


# In-call face re-check: every this many seconds per participant, one
# quality-approved frontal frame the monitor already decoded is encoded by
# the existing dlib worker process and compared with the enrolled template;
# the median of the last FACE_RECHECK_MEDIAN_SAMPLES measured distances
# replaces the join distance. 0 disables it (the join distance is then kept
# for the whole call). Default, not a calibrated value.
FACE_RECHECK_SECONDS = _recheck_seconds()
# The in-call face distance is the median of this many most recent measured
# samples below verification_fusion.FACE_MEDIAN_MAX_DISTANCE (the join
# distance seeds the window), so one blurred frame of the genuine user does
# not move the score. A sample at or above FACE_MISMATCH_DISTANCE (a
# different person) is used at once, clears the history and bypasses every
# hold (verification_fusion.next_face_distance). Frames that cannot be
# measured (no face, several faces, not frontal, encoding failed) are never
# added.
FACE_RECHECK_MEDIAN_SAMPLES = max(
    1, int(os.getenv("DEEPSHIELD_FACE_RECHECK_MEDIAN_SAMPLES", "3") or 3)
)
# A sample skipped for pose, box or a hand over the face (no encoder run) is
# retried after this many seconds instead of waiting a whole
# FACE_RECHECK_SECONDS interval.
FACE_RECHECK_RETRY_SECONDS = 1.0
# Identity-change cues from the 5 fps analysis start a re-check at once
# (FACE_RECHECK trigger=face_jump|reappeared|face_count|geometry) instead of
# waiting for the interval: the face box jumping (cv_engine.face_box_jumps
# limits), the face coming back after at least FACE_REAPPEAR_MIN_ABSENT_SECONDS
# without one, the number of faces changing, or the rigid landmark geometry
# moving FACE_GEOMETRY_TRIGGER (mean relative change) away from the last
# checked frame. Cue re-checks start at most once per
# FACE_TRIGGER_MIN_GAP_SECONDS (the dlib process is shared); a cue that could
# not be checked yet stays pending for FACE_TRIGGER_PENDING_SECONDS.
FACE_REAPPEAR_MIN_ABSENT_SECONDS = 0.5
FACE_GEOMETRY_TRIGGER = 0.12
FACE_TRIGGER_MIN_GAP_SECONDS = 1.0
FACE_TRIGGER_PENDING_SECONDS = 5.0
# No face re-check for this long after a liveness check ends: the camera
# comes back live and the hand may still be over the face.
FACE_RECHECK_AFTER_CHECK_GRACE_SECONDS = 2.0
# A hand box covering at least this share of the face box makes a re-check
# frame "occluded": it is never encoded (an occluded face reads as a stranger).
FACE_OCCLUSION_MIN_OVERLAP = 0.10
# Rigid landmarks (eye corners, nose, forehead, chin, cheeks) for the cheap
# identity geometry signature; mouth points are left out (expressions).
_GEOMETRY_LANDMARKS = (33, 263, 133, 362, 1, 168, 10, 152, 234, 454)
# Appearance checks (appearance/): only while one is enabled (a registered
# check with a weight above 0), one decoded single-face frame every this many
# seconds is added to a short buffer and the checks are scored on it.
APPEARANCE_SAMPLE_SECONDS = 2.0
APPEARANCE_LIVE_FRAMES = 5
# Known-box dlib encoder (patchable in tests). One re-check at a time across
# the whole server: the encoder process is shared with join verification
# and enrollment, so a busy encoder skips the re-check instead of queueing.
FACE_ENCODER = ml_signals.compute_encoding_at
# What FACE_ENCODER computes, for logs: the same dlib ResNet encoding at the
# same MediaPipe Face Mesh box as enrollment and join (FACE_TEMPLATE_PROVENANCE).
FACE_ENCODER_LABEL = "dlib_resnet_128d@mediapipe_box"
_face_recheck_in_flight = False
# The Trust Dashboard entry is recomputed at most this often per participant
# and broadcast only when it changed; a participant's summary is pushed to
# the room at most every SUMMARY_PUBLISH_INTERVAL_SECONDS from the frame loop.
TRUST_DASHBOARD_MIN_INTERVAL_SECONDS = 2.0
SUMMARY_PUBLISH_INTERVAL_SECONDS = 2.0
# Displayed per-signal scores are an exponential moving average over
# dashboard updates with this weight on the newest value.
DASHBOARD_SCORE_EMA_ALPHA = 0.3
# A behavioural or GenConViT value that is missing (no fresh data, not a
# failure) keeps its last good value this long before it counts as absent.
SIGNAL_HOLD_SECONDS = 30.0
# BEHAVIORAL_SCORE / GENCONVIT_SCORE lines: at most one per this many seconds
# per participant (a GenConViT line also whenever the liveness blend turns
# on or off).
SCORE_LOG_INTERVAL_SECONDS = 5.0


def _env_float(name, default, low, high):
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be a number") from exc
    if not (math.isfinite(value) and low <= value <= high):
        raise RuntimeError(f"{name} must be between {low} and {high}")
    return value


# GenConViT input gate. A sampled frame is sent only when the face crop is
# at least GENCONVIT_MIN_FACE_PX on its short side (at the resolution LiveKit
# delivered) and its sharpness (variance of the Laplacian at
# GENCONVIT_SHARPNESS_WIDTH px wide) is at least GENCONVIT_MIN_SHARPNESS.
# Blurry, heavily compressed or tiny faces read as "fake" to the model; a
# skipped frame is retried on the next analysed frame. Defaults are
# conservative starting points: compare the logged sharpness of both laptops
# (GENCONVIT_SCORE / GENCONVIT_SKIP lines) and tune.
GENCONVIT_MIN_FACE_PX = int(_env_float("DEEPSHIELD_GENCONVIT_MIN_FACE_PX", 80, 16, 1024))
GENCONVIT_MIN_SHARPNESS = _env_float("DEEPSHIELD_GENCONVIT_MIN_SHARPNESS", 20.0, 0.0, 10000.0)
GENCONVIT_SHARPNESS_WIDTH = 128
# GenConViT's input size (deepfake/preprocessing.INPUT_SIZE); smaller crops
# are upscaled to it.
GENCONVIT_INPUT_SIZE = (224, 224)
# Fallback when the gate passes nothing: after GENCONVIT_FALLBACK_AFTER_SECONDS
# without a frame sent, the minimum face size drops to
# GENCONVIT_FALLBACK_MIN_FACE_PX for that participant (the crop is upscaled
# to the model input); after GENCONVIT_FLOOR_AFTER_SECONDS any face of at
# least GENCONVIT_FLOOR_MIN_FACE_PX is sent, sharpness ignored, so the score
# is never empty for long. Logged as GENCONVIT_FALLBACK. A frame passing the
# normal gate ends the fallback.
GENCONVIT_FALLBACK_AFTER_SECONDS = 10.0
GENCONVIT_FALLBACK_MIN_FACE_PX = min(
    GENCONVIT_MIN_FACE_PX,
    int(_env_float("DEEPSHIELD_GENCONVIT_FALLBACK_MIN_FACE_PX", 64, 16, 1024)),
)
GENCONVIT_FLOOR_AFTER_SECONDS = 15.0
GENCONVIT_FLOOR_MIN_FACE_PX = 32
# The monitor re-asks for the HIGH layer at most this often while the
# delivered resolution is below the best seen on the track.
LAYER_REQUEST_MIN_INTERVAL_SECONDS = 2.0

DEVIATION_ID_MISMATCH = verification_fusion.REASON_ID_MISMATCH
DEVIATION_NO_BASELINE = verification_fusion.REASON_NO_BASELINE
DEVIATION_BASELINE_PROVISIONAL = verification_fusion.REASON_BASELINE_PROVISIONAL
DEVIATION_STALE_FRAMES = "STALE_FRAMES"
DEVIATION_INSUFFICIENT_WINDOW = "INSUFFICIENT_WINDOW"


def deviation_unavailable_reason(
    *,
    user_found,
    baseline_status,
    baseline_reason_codes,
    last_valid_age_seconds,
    risk,
    track_status,
    quality_reasons=(),
):
    """Return (reason_code, detail_codes) explaining a missing deviation.

    reason_code is None when a deviation value is available. Checks run in
    precondition order, so the first unmet precondition is reported.
    """
    if not user_found:
        return DEVIATION_ID_MISMATCH, ["no_user_record_for_identity"]
    if baseline_status in {"missing", "unavailable"}:
        return DEVIATION_NO_BASELINE, list(baseline_reason_codes or [])
    if baseline_status == "provisional":
        return DEVIATION_BASELINE_PROVISIONAL, list(baseline_reason_codes or [])
    if (
        last_valid_age_seconds is None
        or last_valid_age_seconds > DEVIATION_STALE_AFTER_SECONDS
    ):
        return DEVIATION_STALE_FRAMES, [track_status, *quality_reasons]
    if not isinstance(risk, dict) or risk.get("status") not in {
        "low_risk",
        "elevated_risk",
    }:
        details = list(risk.get("reason_codes") or []) if isinstance(risk, dict) else []
        return DEVIATION_INSUFFICIENT_WINDOW, details or ["no_assessment_yet"]
    return None, []


class LiveKitMonitoringUnavailable(RuntimeError):
    pass


def _finite(value):
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _default_deepfake_summary():
    return {
        "status": "UNAVAILABLE",
        "model_available": False,
        "valid_observations": 0,
        "minimum_observations": 3,
        "last_observation_at": None,
        "maximum_age_seconds": 30.0,
        "queue_saturated": False,
        "dropped_observations": 0,
        "invalid_observations": 0,
        "interpretation": "uncalibrated",
    }


def _empty_summary(
    room_id,
    identity,
    member=None,
    track_status="waiting_for_video",
    deepfake_summary=None,
):
    member = member or {}
    deepfake_summary = deepfake_summary or _default_deepfake_summary()
    evidence_signals, overrides = verification_fusion.evidence_inputs(
        member.get("trust_evidence")
    )
    fused = verification_fusion.fuse_verification(
        member.get("identity_verification_status"),
        evidence_signals,
        None,
        **overrides,
    )
    return {
        "type": "monitoring_update",
        "room_id": room_id,
        "participant_identity": identity,
        "analysis_source": "livekit_subscribed_track",
        "video_track_status": track_status,
        "identity_verification_status": member.get(
            "identity_verification_status", "unavailable"
        ),
        "gaze_verification_status": member.get(
            "gaze_verification_status", "unavailable"
        ),
        "behavioral_baseline_status": "unavailable",
        "live_features": {
            "ear": None,
            "blink_frequency_per_minute": None,
            "mar": None,
            "head_pose": None,
            "gaze": None,
        },
        "behavioral_deviation": None,
        "behavioral_risk": {
            "status": "insufficient",
            "value": None,
            "coverage": 0.0,
            "reason_codes": ["no_valid_observation"],
        },
        "signal_quality": {
            "status": "unavailable",
            "valid_frames": 0,
            "invalid_frames": 0,
            "duplicate_frames": 0,
            "observation_duration_ms": 0.0,
            "reasons": [],
        },
        "visual_deepfake_detection_status": deepfake_summary["status"].lower(),
        "visual_deepfake_detection": deepfake_summary,
        "last_processed_frame_at": None,
        "last_valid_observation_at": None,
        "verification_result": verification_fusion.public_result(fused),
        "trust_dashboard": verification_fusion.public_dashboard(
            fused, verification_fusion.badge_for(fused)
        ),
    }


def _sanitize_summary(event, room_id, identity):
    if (
        not isinstance(event, dict)
        or event.get("type") != "monitoring_update"
        or event.get("room_id") != room_id
        or event.get("participant_identity") != identity
    ):
        return None

    def safe_status(value, allowed, fallback):
        return value if isinstance(value, str) and value in allowed else fallback

    def safe_timestamp(value):
        if not isinstance(value, str) or len(value) > 64:
            return None
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        return value if parsed.tzinfo is not None else None

    def safe_count(value):
        if isinstance(value, bool):
            return 0
        try:
            return max(0, int(value))
        except (TypeError, ValueError, OverflowError):
            return 0

    def safe_unit(value):
        number = _finite(value)
        return number if number is not None and 0.0 <= number <= 1.0 else None

    features = event.get("live_features")
    features = features if isinstance(features, dict) else {}
    pose = features.get("head_pose")
    pose = pose if isinstance(pose, dict) else {}
    gaze = features.get("gaze")
    gaze = gaze if isinstance(gaze, dict) else {}
    risk = event.get("behavioral_risk")
    risk = risk if isinstance(risk, dict) else {}
    quality = event.get("signal_quality")
    quality = quality if isinstance(quality, dict) else {}
    deepfake = event.get("visual_deepfake_detection")
    deepfake = deepfake if isinstance(deepfake, dict) else {}
    reasons = quality.get("reasons")
    reasons = reasons if isinstance(reasons, list) else []
    reason_codes = risk.get("reason_codes")
    reason_codes = reason_codes if isinstance(reason_codes, list) else []
    verification = event.get("verification_result")
    verification = verification if isinstance(verification, dict) else {}

    return {
        "type": "monitoring_update",
        "room_id": room_id,
        "participant_identity": identity,
        "analysis_source": "livekit_subscribed_track",
        "video_track_status": safe_status(
            event.get("video_track_status"),
            {
                "waiting_for_video", "subscribed", "no_frames",
                "processing_limited", "analysis_capacity_limited",
                "analysis_unavailable", "muted",
                "unsubscribed", "unpublished", "participant_disconnected",
                "participant_left_room", "reconnecting", "monitor_stopped",
                "worker_unavailable",
            },
            "worker_unavailable",
        ),
        "identity_verification_status": safe_status(
            event.get("identity_verification_status"),
            {"verified", "incomplete", "unavailable", "unknown"},
            "unavailable",
        ),
        "gaze_verification_status": safe_status(
            event.get("gaze_verification_status"),
            {"passed", "failed", "unavailable", "unknown"},
            "unavailable",
        ),
        "behavioral_baseline_status": safe_status(
            event.get("behavioral_baseline_status"),
            {"established", "provisional", "missing", "unavailable"},
            "unavailable",
        ),
        "live_features": {
            "ear": _finite(features.get("ear")),
            "blink_frequency_per_minute": _finite(
                features.get("blink_frequency_per_minute")
            ),
            "mar": _finite(features.get("mar")),
            "head_pose": {
                key: _finite(pose.get(key))
                for key in ("yaw", "pitch", "roll")
            },
            "gaze": {
                "x": _finite(gaze.get("x")),
                "y": _finite(gaze.get("y")),
            },
        },
        "behavioral_deviation": safe_unit(event.get("behavioral_deviation")),
        "behavioral_risk": {
            "status": safe_status(
                risk.get("status"),
                {"low_risk", "elevated_risk", "insufficient"},
                "insufficient",
            ),
            "value": safe_unit(risk.get("value")),
            "coverage": safe_unit(risk.get("coverage")) or 0.0,
            "reason_codes": [
                value[:64]
                for value in reason_codes[:8]
                if isinstance(value, str)
            ],
        },
        "signal_quality": {
            "status": safe_status(
                quality.get("status"),
                {"good", "insufficient_data", "unavailable"},
                "unavailable",
            ),
            "valid_frames": safe_count(quality.get("valid_frames", 0)),
            "invalid_frames": safe_count(quality.get("invalid_frames", 0)),
            "duplicate_frames": safe_count(quality.get("duplicate_frames", 0)),
            "observation_duration_ms": _finite(
                quality.get("observation_duration_ms")
            ) or 0.0,
            "reasons": [
                value[:64] for value in reasons[:8] if isinstance(value, str)
            ],
        },
        "visual_deepfake_detection_status": safe_status(
            deepfake.get("status"),
            {
                "UNAVAILABLE",
                "INSUFFICIENT_DATA",
                "PROCESSING",
                "PRELIMINARY_SIGNAL",
            },
            "UNAVAILABLE",
        ).lower(),
        "visual_deepfake_detection": {
            "status": safe_status(
                deepfake.get("status"),
                {
                    "UNAVAILABLE",
                    "INSUFFICIENT_DATA",
                    "PROCESSING",
                    "PRELIMINARY_SIGNAL",
                },
                "UNAVAILABLE",
            ),
            "model_available": (
                deepfake.get("model_available")
                if isinstance(deepfake.get("model_available"), bool)
                else False
            ),
            "valid_observations": min(
                safe_count(deepfake.get("valid_observations", 0)), 16
            ),
            "minimum_observations": min(
                max(1, safe_count(deepfake.get("minimum_observations", 3))),
                16,
            ),
            "last_observation_at": safe_timestamp(
                deepfake.get("last_observation_at")
            ),
            "maximum_age_seconds": min(
                max(_finite(deepfake.get("maximum_age_seconds")) or 30.0, 10.0),
                120.0,
            ),
            "queue_saturated": (
                deepfake.get("queue_saturated")
                if isinstance(deepfake.get("queue_saturated"), bool)
                else False
            ),
            "dropped_observations": min(
                safe_count(deepfake.get("dropped_observations", 0)), 1000000
            ),
            "invalid_observations": min(
                safe_count(deepfake.get("invalid_observations", 0)), 1000000
            ),
            "interpretation": "uncalibrated",
        },
        "last_processed_frame_at": safe_timestamp(
            event.get("last_processed_frame_at")
        ),
        "last_valid_observation_at": safe_timestamp(
            event.get("last_valid_observation_at")
        ),
        "verification_result": {
            "status": safe_status(
                verification.get("status"),
                verification_fusion.STATUSES,
                verification_fusion.CHECKING,
            ),
            "reason": safe_status(
                verification.get("reason"),
                verification_fusion.REASONS,
                verification_fusion.REASON_INSUFFICIENT_SIGNALS,
            ),
        },
        "trust_dashboard": _sanitize_trust_dashboard(
            event.get("trust_dashboard"), safe_unit, safe_timestamp
        ),
        **_sanitize_verification_debug(event.get("verification_debug")),
    }


def _sanitize_trust_dashboard(dashboard, safe_unit, safe_timestamp):
    """Exactly the verification_fusion.public_dashboard() shape, re-validated:
    unknown keys are dropped, scores are unit values rounded to 2 decimals."""
    dashboard = dashboard if isinstance(dashboard, dict) else {}
    badge = dashboard.get("badge")
    badge = (
        badge
        if isinstance(badge, str) and badge in verification_fusion.BADGE_LABELS
        else verification_fusion.GREY
    )
    reason = dashboard.get("reason")
    signals = dashboard.get("signals")
    signals = signals if isinstance(signals, dict) else {}

    def rounded(value):
        number = safe_unit(value)
        return None if number is None else round(number, 2)

    clean = {}
    for name in verification_fusion.PUBLIC_SIGNAL_NAMES.values():
        item = signals.get(name)
        item = item if isinstance(item, dict) else {}
        score = rounded(item.get("score"))
        clean[name] = {
            "score": score,
            "available": score is not None,
            "weight": rounded(item.get("weight")) or 0.0,
        }
    return {
        "overall": rounded(dashboard.get("overall")),
        "badge": badge,
        "label": verification_fusion.BADGE_LABELS[badge],
        "reason": (
            reason
            if isinstance(reason, str) and reason in verification_fusion.REASONS
            else verification_fusion.REASON_INSUFFICIENT_SIGNALS
        ),
        "signals": clean,
        "updated_at": safe_timestamp(dashboard.get("updated_at")),
    }


def _sanitize_verification_debug(debug):
    """{"verification_debug": ...} when the event carries one, else {}.

    Present only when the server enabled it (verification_fusion
    .debug_enabled()); signal names are limited to the fusion's own.
    """
    if not isinstance(debug, dict) or not verification_fusion.debug_enabled():
        return {}
    signals = debug.get("signals")
    signals = signals if isinstance(signals, dict) else {}
    detail = debug.get("baseline_detail")
    detail = detail if isinstance(detail, list) else []
    return {
        "verification_debug": {
            "score": _finite(debug.get("score")),
            "available_weight": _finite(debug.get("available_weight")),
            "min_available_weight": _finite(debug.get("min_available_weight")),
            "verified_min_score": _finite(debug.get("verified_min_score")),
            "signals": {
                name: {
                    key: _finite(value.get(key))
                    for key in ("value", "weight", "contribution")
                }
                for name, value in signals.items()
                if name in verification_fusion.FUSION_WEIGHTS and isinstance(value, dict)
            },
            "baseline_detail": [
                item[:64] for item in detail[:8] if isinstance(item, str)
            ],
        }
    }


def _profile_baseline(profile):
    loaded = load_established_behavioral_baseline(profile)
    if loaded["status"] == "available":
        return "established", loaded
    if isinstance(profile, dict) and profile.get("status") == "provisional":
        return "provisional", loaded
    if profile is None:
        return "missing", loaded
    return "unavailable", loaded


def _baseline_for_risk(baseline_load):
    snapshot = baseline_load.get("snapshot")
    if not isinstance(snapshot, dict):
        return None
    return {
        "version": snapshot["profile_version"],
        "status": "established",
        "baseline": {
            "version": snapshot["baseline_version"],
            "status": "established",
            "features": snapshot["features"],
            "consistency": snapshot["consistency"],
        },
    }


def _landmarks_in_enrollment_aspect(
    landmarks, width, height, target_aspect=FALLBACK_ENROLLMENT_FRAME_ASPECT
):
    """Rescale normalized x so x/y ratios match the enrollment frame aspect.

    Scales about the face's mean x so the face stays in place in the frame.
    Yaw, pitch and gaze are per-axis ratios and are unaffected.
    """
    if not landmarks or width < 1 or height < 1:
        return landmarks
    scale = (width / height) / target_aspect
    if abs(scale - 1.0) < 1e-3:
        return landmarks
    center_x = sum(point.x for point in landmarks) / len(landmarks)
    return [
        point._replace(x=center_x + (point.x - center_x) * scale)
        for point in landmarks
    ]


def _enrollment_aspect(profile, room_id, identity):
    """Width/height of the participant's enrollment capture."""
    if not isinstance(profile, dict):
        # No profile, so no baseline to compare against; the aspect is moot.
        return FALLBACK_ENROLLMENT_FRAME_ASPECT
    resolution = capture_resolution(profile.get("capture_resolution"))
    if resolution is None:
        logger.warning(
            "No stored enrollment capture resolution room=%s participant=%s; "
            "rescaling live landmarks to the 4:3 fallback. Re-enroll to store it.",
            room_id,
            identity,
        )
        return FALLBACK_ENROLLMENT_FRAME_ASPECT
    return resolution["width"] / resolution["height"]


def _windowed_quality(quality):
    """Quality counts over the rolling window, for the ratio gates."""
    windowed = dict(quality or {})
    for key, window_key in (
        ("total_received_frames", "window_received_frames"),
        ("valid_frames", "window_valid_frames"),
        ("invalid_frames", "window_invalid_frames"),
        ("duplicate_frames", "window_duplicate_frames"),
    ):
        if window_key in windowed:
            windowed[key] = windowed[window_key]
    return windowed


def _frame_to_bgr(video_frame):
    """The analysis frame (BGR, at most MAX_ANALYSIS_WIDTH wide), or None."""
    full_rgb = _frame_to_rgb_full(video_frame)
    return None if full_rgb is None else _analysis_bgr(full_rgb)


def _analysis_bgr(rgb):
    height, width = rgb.shape[:2]
    if width > MAX_ANALYSIS_WIDTH:
        resized_height = max(1, round(height * MAX_ANALYSIS_WIDTH / width))
        rgb = cv2.resize(
            rgb, (MAX_ANALYSIS_WIDTH, resized_height), interpolation=cv2.INTER_AREA,
        )
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _frame_to_rgb_full(video_frame):
    """The received frame as an RGB array at full resolution, or None.
    Native (I420) frames are converted here, off the event loop."""
    width = int(video_frame.width)
    height = int(video_frame.height)
    if (
        width < 1
        or height < 1
        or width > MAX_FRAME_WIDTH
        or height > MAX_FRAME_HEIGHT
        or width * height > MAX_FRAME_PIXELS
    ):
        return None

    frame = (
        video_frame
        if video_frame.type == rtc.VideoBufferType.RGB24
        else video_frame.convert(rtc.VideoBufferType.RGB24)
    )
    return np.frombuffer(frame.data, dtype=np.uint8).reshape(
        (frame.height, frame.width, 3)
    )


def deepfake_frame_quality(frame_bgr, landmarks):
    """Size and sharpness of the face GenConViT would see in this frame:
    {"frame": (w, h), "face": (w, h) or None, "sharpness": float or None,
    "ok": bool, "reason": None or why it is skipped}. Sharpness is the
    variance of the Laplacian of the face crop scaled to
    GENCONVIT_SHARPNESS_WIDTH px wide, so it does not depend on the
    resolution LiveKit delivers."""
    quality = {"frame": None, "face": None, "sharpness": None, "ok": False,
               "reason": "no_face"}
    if frame_bgr is None or not landmarks:
        return quality
    height, width = frame_bgr.shape[:2]
    quality["frame"] = (int(width), int(height))
    bounds = cv_engine.face_crop_bounds(landmarks, int(width), int(height))
    if not bounds:
        return quality
    left, top, right, bottom = bounds
    quality["face"] = (right - left, bottom - top)
    crop = frame_bgr[top:bottom, left:right]
    if crop.size == 0:
        return quality
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    scale = GENCONVIT_SHARPNESS_WIDTH / max(1, gray.shape[1])
    gray = cv2.resize(
        gray,
        (GENCONVIT_SHARPNESS_WIDTH, max(1, round(gray.shape[0] * scale))),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
    )
    quality["sharpness"] = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return genconvit_gate(quality)


def genconvit_gate(quality, min_face_px=None, min_sharpness=None):
    """quality (from deepfake_frame_quality) judged against a face-size and
    sharpness minimum (default: the normal gate). Returns a new dict with
    "ok", "reason" and the "min_face_px" used."""
    min_face_px = GENCONVIT_MIN_FACE_PX if min_face_px is None else min_face_px
    min_sharpness = GENCONVIT_MIN_SHARPNESS if min_sharpness is None else min_sharpness
    judged = {**quality, "ok": False, "min_face_px": int(min_face_px)}
    face, sharpness = judged.get("face"), judged.get("sharpness")
    if not face or sharpness is None:
        judged["reason"] = judged.get("reason") or "no_face"
    elif min(face) < min_face_px:
        judged["reason"] = "face_too_small"
    elif sharpness < min_sharpness:
        judged["reason"] = "blurry"
    else:
        judged["ok"], judged["reason"] = True, None
    return judged


def _identity_cues(frame_bgr, landmarks):
    """Cheap per-frame identity cues for the face re-check triggers: the
    face box in a fixed 1000 px wide frame (independent of the delivered
    resolution) and, on a frontal face, a rigid landmark-geometry signature
    (pairwise distances over the inter-ocular distance). None when there is
    no single face."""
    if frame_bgr is None or not landmarks:
        return None
    height, width = frame_bgr.shape[:2]
    if width < 2 or height < 2:
        return None
    ref_w, ref_h = 1000, max(2, round(1000 * height / width))
    cues = {"box": cv_engine.face_box(landmarks, ref_w, ref_h), "signature": None}
    if len(landmarks) > max(_GEOMETRY_LANDMARKS) and cv_engine.is_identity_frontal(landmarks):
        try:
            points = [
                (float(landmarks[i].x) * ref_w, float(landmarks[i].y) * ref_h)
                for i in _GEOMETRY_LANDMARKS
            ]
        except (AttributeError, TypeError, ValueError):
            points = None
        if points:
            scale = math.dist(points[0], points[1])
            if scale > 1e-6:
                cues["signature"] = tuple(
                    math.dist(points[a], points[b]) / scale
                    for a in range(len(points)) for b in range(a + 1, len(points))
                    if (a, b) != (0, 1)
                )
    return cues


def geometry_change(first, second):
    """Mean relative change between two geometry signatures, or None."""
    if not first or not second or len(first) != len(second):
        return None
    return statistics.fmean(
        abs(a - b) / max(1e-6, (a + b) / 2.0) for a, b in zip(first, second)
    )


def _hand_over_face(frame, box):
    """Share of the (top, right, bottom, left) face box covered by the
    bounding box of the most-overlapping detected hand (0.0 without one)."""
    hands = cv_engine.extract_hand_landmarks(frame)
    top, right, bottom, left = box
    height, width = frame.shape[:2]
    area = max(1, (right - left) * (bottom - top))
    best = 0.0
    for hand in hands or []:
        xs = [min(max(p.x, 0.0), 1.0) * width for p in hand]
        ys = [min(max(p.y, 0.0), 1.0) * height for p in hand]
        overlap_w = min(right, max(xs)) - max(left, min(xs))
        overlap_h = min(bottom, max(ys)) - max(top, min(ys))
        if overlap_w > 0 and overlap_h > 0:
            best = max(best, overlap_w * overlap_h / area)
    return best


# Patchable in tests: share of the face box a hand covers in a frame.
FACE_OCCLUSION_DETECTOR = _hand_over_face


def process_livekit_video_frame(
    video_frame,
    behavioral_state,
    baseline_load,
    monotonic_timestamp_ms,
    frame_id,
    frame_hash,
    include_deepfake_input=False,
    face_tracker=None,
    enrollment_aspect=None,
    include_face_input=False,
    baseline=None,
):
    """Analyze behavior and optionally return internal single-face crop inputs.

    include_face_input returns the decoded frame and its landmarks as
    face_frame_bgr / face_landmarks (server-internal, for the face re-check).
    ``baseline`` (risk-assessment form) replaces the enrolled one from
    baseline_load, e.g. after in-call adaptation.
    """
    full_rgb = _frame_to_rgb_full(video_frame)
    frame = None if full_rgb is None else _analysis_bgr(full_rgb)
    if frame is None:
        observation = sessions.process_live_behavioral_frame(
            behavioral_state,
            None,
            monotonic_timestamp_ms,
            frame_id=frame_id,
            frame_hash=frame_hash,
        )
        snapshot = sessions.snapshot_live_behavioral(behavioral_state)
        return {
            "valid": False,
            "reason": "invalid_frame_dimensions",
            "observation": observation,
            "snapshot": snapshot,
            "measurements": None,
            "risk": None,
            "deepfake_frame_bgr": None,
            "deepfake_landmarks": None,
            "deepfake_quality": None,
            "face_frame_bgr": None,
            "face_landmarks": None,            "face_count": None,
            "identity_cues": None,
        }

    if not cv_engine.occlusion_frame_quality(frame):
        landmarks = None
        face_count = 0
        rejection_reason = "poor_lighting"
    else:
        landmarks, face_count = (
            face_tracker.process(frame)
            if face_tracker is not None
            else cv_engine.extract_landmarks_with_face_count(frame)
        )
        rejection_reason = (
            "face_not_found"
            if face_count == 0
            else "multiple_faces"
            if face_count > 1
            else None
        )

    if rejection_reason in BEHAVIOR_NEUTRAL_REJECTIONS:
        # Nothing to compare: not an observation (see the constant).
        return {
            "valid": False,
            "reason": rejection_reason,
            "observation": None,
            "snapshot": sessions.snapshot_live_behavioral(behavioral_state),
            "measurements": None,
            "risk": None,
            "deepfake_frame_bgr": None,
            "deepfake_landmarks": None,
            "deepfake_quality": None,
            "face_frame_bgr": None,
            "face_landmarks": None,            # poor_lighting: faces were not looked for (unknown, not 0).
            "face_count": None if rejection_reason == "poor_lighting" else face_count,
            "identity_cues": None,
        }

    usable_landmarks = landmarks if face_count == 1 else None
    feature_landmarks = (
        _landmarks_in_enrollment_aspect(
            usable_landmarks,
            frame.shape[1],
            frame.shape[0],
            enrollment_aspect or FALLBACK_ENROLLMENT_FRAME_ASPECT,
        )
        if usable_landmarks is not None
        else None
    )
    observation = sessions.process_live_behavioral_frame(
        behavioral_state,
        feature_landmarks,
        monotonic_timestamp_ms,
        frame_id=frame_id,
        frame_hash=frame_hash,
    )
    snapshot = sessions.snapshot_live_behavioral(behavioral_state)
    measurements = None
    risk = None
    deepfake_frame_bgr = None
    deepfake_landmarks = None
    deepfake_quality = None
    face_frame_bgr = None
    face_landmarks = None

    if usable_landmarks is not None and observation.get("frame_quality_status") == "valid":
        gaze_x, gaze_y = cv_engine.estimate_gaze(usable_landmarks)
        head_pose = observation.get("head_pose") or {}
        measurements = {
            "ear": _finite(observation.get("ear")),
            # Not measurable at this sampling rate; see
            # LIVE_EXCLUDED_BEHAVIORAL_FEATURES. Reported as absent, not 0.
            "blink_frequency_per_minute": None,
            "mar": _finite(observation.get("mar")),
            # yaw/pitch are unitless face-geometry proxies; roll is degrees.
            "head_pose": {
                "yaw": _finite(head_pose.get("yaw")),
                "pitch": _finite(head_pose.get("pitch")),
                "roll": _finite(head_pose.get("roll_degrees")),
            },
            "gaze": {"x": _finite(gaze_x), "y": _finite(gaze_y)},
        }
        if baseline is None:
            baseline = _baseline_for_risk(baseline_load)
        if baseline is not None:
            face_px, face_luma = _face_conditions(frame, usable_landmarks)
            tolerance, size_factor, light_factor = condition_tolerance(
                face_px, face_luma
            )
            risk = assess_live_behaviour(
                baseline,
                snapshot["live_features"],
                _windowed_quality(snapshot["quality"]),
                excluded_features=LIVE_EXCLUDED_BEHAVIORAL_FEATURES,
                tolerance=tolerance,
            )
            risk["conditions"] = {
                "face_px": face_px,
                "face_luma": face_luma,
                "size_factor": size_factor,
                "light_factor": light_factor,
            }
        if include_deepfake_input:
            # GenConViT gets the frame at the resolution LiveKit delivered,
            # not the analysis downscale: the landmarks are normalized.
            deepfake_frame_bgr = (
                frame
                if full_rgb.shape[1] <= frame.shape[1]
                else cv2.cvtColor(full_rgb, cv2.COLOR_RGB2BGR)
            )
            deepfake_landmarks = usable_landmarks
            deepfake_quality = deepfake_frame_quality(deepfake_frame_bgr, usable_landmarks)
        if include_face_input:
            face_frame_bgr = frame
            face_landmarks = usable_landmarks

    return {
        "valid": measurements is not None,
        "reason": rejection_reason or (
            "duplicate_frame_content"
            if observation.get("frame_quality_status") == "duplicate"
            else None
            if measurements is not None
            else "invalid_behavioral_observation"
        ),
        "observation": observation,
        "snapshot": snapshot,
        "measurements": measurements,
        "risk": risk,
        "deepfake_frame_bgr": deepfake_frame_bgr,
        "deepfake_landmarks": deepfake_landmarks,
        "deepfake_quality": deepfake_quality,
        "face_frame_bgr": face_frame_bgr,
        "face_landmarks": face_landmarks,
        "face_count": face_count,
        "identity_cues": (
            _identity_cues(frame, usable_landmarks)
            if usable_landmarks is not None else None
        ),
    }


def _face_conditions(frame_bgr, landmarks):
    """(face width in px, mean face luma 0-255) in the analysis frame, for
    condition_tolerance(); (None, None) when unknown."""
    try:
        height, width = frame_bgr.shape[:2]
        bounds = cv_engine.face_crop_bounds(landmarks, int(width), int(height))
        if not bounds:
            return None, None
        left, top, right, bottom = bounds
        crop = frame_bgr[top:bottom, left:right]
        if crop.size == 0:
            return float(right - left), None
        luma = float(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).mean())
        return float(right - left), luma
    except (cv2.error, AttributeError, TypeError, ValueError):
        return None, None


def _face_recheck_sample(frame, landmarks, enrolled_encoding):
    """(distance or None, status, detail) for one in-call face re-check
    frame. status: "measured", "no_frame", "not_frontal", "no_box",
    "occluded" (a hand over the face: never encoded), "encoding_failed" or
    "invalid_distance"; detail has the frame and
    face-box size (pixels) and the yaw/pitch proxies, for FACE_RECHECK.
    Runs off the event loop; the encoder runs in the dlib worker process."""
    detail = {"frame": None, "box": None, "yaw": None, "pitch": None, "hand": None}
    if frame is None or not landmarks:
        return None, "no_frame", detail
    detail["frame"] = (int(frame.shape[1]), int(frame.shape[0]))
    pose = cv_engine.head_pose_proxies(landmarks)
    if pose is not None:
        detail["yaw"], detail["pitch"] = pose
    if not cv_engine.is_identity_frontal(landmarks):
        return None, "not_frontal", detail
    box = cv_engine.face_box(landmarks, frame.shape[1], frame.shape[0])
    if box is None:
        return None, "no_box", detail
    top, right, bottom, left = box
    detail["box"] = (right - left, bottom - top)
    try:
        detail["hand"] = float(FACE_OCCLUSION_DETECTOR(frame, box))
    except Exception:  # the guard must never block a re-check
        logger.warning("Hand-over-face check failed; re-check continues.", exc_info=True)
        detail["hand"] = None
    if detail["hand"] is not None and detail["hand"] >= FACE_OCCLUSION_MIN_OVERLAP:
        return None, "occluded", detail
    try:
        encoding = validate_face_encoding(FACE_ENCODER(frame, box))
    except FaceEncodingError:
        return None, "encoding_failed", detail
    distance = _finite(sessions.l2_distance(enrolled_encoding, encoding))
    if distance is None or distance < 0:
        return None, "invalid_distance", detail
    return distance, "measured", detail


def _template_label(user):
    """How the stored face template was made, for FACE_RECHECK logs:
    "mediapipe_box" (the encoder and box the re-check uses), another
    box_source from the provenance marker, or "unmarked" (an older
    template without one)."""
    marker = user.get("face_encoding_provenance") if isinstance(user, dict) else None
    if not isinstance(marker, dict) or not isinstance(marker.get("box_source"), str):
        return "unmarked"
    if (
        marker.get("encoder") == FACE_TEMPLATE_PROVENANCE["encoder"]
        and marker["box_source"] == FACE_TEMPLATE_PROVENANCE["box_source"]
    ):
        return "mediapipe_box"
    return marker["box_source"][:32]


def _face_distance_to_template(frame, landmarks, enrolled_encoding):
    """Distance from the enrolled template to the one frontal face in a
    quality-approved frame, or None when the frame is not usable."""
    return _face_recheck_sample(frame, landmarks, enrolled_encoding)[0]


def _log_size(size):
    return "N/A" if not size else f"{size[0]}x{size[1]}"


def _log_value(value, digits=4):
    return "N/A" if value is None else f"{value:.{digits}f}"


def _record_rejected_frame(
    behavioral_state,
    monotonic_timestamp_ms,
    frame_id,
    frame_hash,
):
    observation = sessions.process_live_behavioral_frame(
        behavioral_state,
        None,
        monotonic_timestamp_ms,
        frame_id=frame_id,
        frame_hash=frame_hash,
    )
    return observation, sessions.snapshot_live_behavioral(behavioral_state)


class ParticipantPipeline:
    def __init__(
        self,
        room_monitor,
        identity,
        member,
        baseline_status,
        baseline_load,
        user_found=True,
        baseline_log_detail=None,
        enrollment_aspect=FALLBACK_ENROLLMENT_FRAME_ASPECT,
        enrolled_encoding=None,
        appearance_features=None,
        template_label="unmarked",
    ):
        self.room_monitor = room_monitor
        self.room_id = room_monitor.room_id
        self.identity = identity
        self.baseline_status = baseline_status
        self.baseline_load = baseline_load
        self.user_found = user_found
        # Server-log-only context (e.g. why a baseline is still provisional);
        # never sent to other participants.
        self.baseline_log_detail = list(baseline_log_detail or [])
        self.enrollment_aspect = enrollment_aspect
        # Enrolled face template, for the in-call face re-check only.
        self.enrolled_encoding = enrolled_encoding
        self.template_label = template_label
        self.last_face_check_monotonic = None
        # Identity-change cues (face re-check triggers): the last single-face
        # box, face count, when the face was last lost, the geometry of the
        # last checked frame, and a cue waiting for a re-check
        # ((reason, since) or None).
        self.cue_box = None
        self.cue_face_count = None
        self.cue_absent_since = None
        self.checked_signature = None
        self.pending_face_trigger = None
        self.last_trigger_recheck_monotonic = None
        self.check_ended_monotonic = None
        # Recent measured in-call distances (median -> face_distance).
        self.face_distances = []
        # Set by a mismatching face re-check; the next fusion drops every
        # hold and smoothing so the low face score shows at once.
        self.face_mismatch_pending = False
        # In-call adaptation of the behavioural baseline (first seconds).
        self.baseline_adapter = LiveBaselineAdapter()
        self.last_behavioral_log = None
        self.last_genconvit_log = None
        self.genconvit_blend_logged = None
        # Appearance checks: the user's stored entries ({} for a legacy
        # user) and the latest combined score (None = no judgement).
        self.appearance_features = appearance_features or {}
        self.appearance_enabled = appearance.any_enabled()
        self.appearance_frames = []
        self.appearance_score = None
        self.last_appearance_monotonic = None
        self.last_dashboard = None
        self.last_dashboard_monotonic = None
        self.last_valid_monotonic = None
        # Check in progress (rooms.start_check): the last fused result before
        # it, the result held while it runs, and when the check paused the
        # behavioural staleness clocks (monotonic).
        self.last_fused = None
        self.held_fused = None
        self.check_paused_monotonic = None
        self._logged_deviation_reason = ()
        # Verification window and the last real behavioral assessment.
        self.track_started_monotonic = None
        self.last_assessed_risk = None
        self.last_assessed_monotonic = None
        self._logged_verification = None
        # Smoothing + hysteresis on the fused score, so a score hovering at
        # the threshold does not flip the badge every few seconds.
        self.score_stabilizer = verification_fusion.ScoreStabilizer()
        # GenConViT frames skipped by the quality gate since the last one sent.
        self.genconvit_skips = 0
        self.last_genconvit_skip_log = None
        # GenConViT gate fallback: when a frame was last sent (or the track
        # started) and the fallback stage in force (0 normal, 1 smaller
        # faces, 2 floor).
        self.genconvit_last_sent_monotonic = None
        self.genconvit_fallback_stage = 0
        # Remote publication of the track (for HIGH layer re-requests), the
        # largest delivered size seen and when the layer was last requested.
        self.publication = None
        self.best_size = None
        self.last_layer_request_monotonic = None
        # Last good value and when it was fresh, per held signal
        # (SIGNAL_HOLD_SECONDS).
        self.held_signals = {}
        # EMA of the displayed per-signal and overall scores.
        self.dashboard_ema = {}
        self.face_tracker = None
        self.behavioral_state = {}
        self.track = None
        self.track_sid = None
        self.stream_task = None
        self.last_media_timestamp_us = None
        self.last_frame_hash = None
        self.last_analysis_monotonic = 0.0
        self.last_publish_monotonic = 0.0
        self.last_valid_observation_at = None
        self.latest_measurements = None
        self.latest_risk = None
        self.latest_signal_quality = {
            "status": "insufficient_data",
            "valid_frames": 0,
            "invalid_frames": 0,
            "duplicate_frames": 0,
            "observation_duration_ms": 0.0,
            "reasons": [],
        }
        self.latest_frame_at = None
        self.video_track_status = "waiting_for_video"
        self.member = member

    def summary(self):
        result = _empty_summary(
            self.room_id,
            self.identity,
            self.member,
            self.video_track_status,
            self.room_monitor.service.deepfake_worker.snapshot(
                self.room_id,
                self.identity,
            ),
        )
        result["behavioral_baseline_status"] = self.baseline_status
        result["live_features"] = self.latest_measurements or result["live_features"]
        reason, details = self.deviation_reason()
        risk = self.latest_risk if isinstance(self.latest_risk, dict) else {}
        if reason is None:
            result["behavioral_deviation"] = risk.get("risk")
            result["behavioral_risk"] = {
                "status": risk.get("status"),
                "value": result["behavioral_deviation"],
                "coverage": _finite(risk.get("coverage")) or 0.0,
                "reason_codes": list(risk.get("reason_codes") or []),
            }
        else:
            result["behavioral_deviation"] = None
            result["behavioral_risk"] = {
                "status": "insufficient",
                "value": None,
                "coverage": _finite(risk.get("coverage")) or 0.0,
                # The explicit reason code always comes first.
                "reason_codes": [reason, *details],
            }
        self._log_deviation_reason(reason, details)
        result["signal_quality"] = dict(self.latest_signal_quality)
        result["last_processed_frame_at"] = self.latest_frame_at
        result["last_valid_observation_at"] = self.last_valid_observation_at
        fused = self.verification()
        result["verification_result"] = verification_fusion.public_result(fused)
        result["trust_dashboard"] = self.trust_dashboard(fused)
        if verification_fusion.debug_enabled():
            result["verification_debug"] = verification_fusion.debug_result(
                fused, self.baseline_log_detail
            )
        return result

    def trust_dashboard(self, fused):
        """public_dashboard() for this participant, recomputed at most every
        TRUST_DASHBOARD_MIN_INTERVAL_SECONDS (a badge change goes at once).
        updated_at moves only when the content changed."""
        now = time.monotonic()
        previous = self.last_dashboard
        badge = verification_fusion.badge_for(
            fused, previous=previous["badge"] if previous is not None else None
        )
        if (
            previous is not None
            and previous["badge"] == badge
            and now - self.last_dashboard_monotonic
            < TRUST_DASHBOARD_MIN_INTERVAL_SECONDS
        ):
            return previous
        self.last_dashboard_monotonic = now
        dashboard = self._smooth_dashboard(
            verification_fusion.public_dashboard(fused, badge)
        )
        if previous is not None and {
            **dashboard, "updated_at": previous["updated_at"]
        } == previous:
            return previous
        dashboard["updated_at"] = datetime.now(timezone.utc).isoformat()
        self.last_dashboard = dashboard
        return dashboard

    def _smooth_dashboard(self, dashboard):
        """EMA (DASHBOARD_SCORE_EMA_ALPHA) of the displayed overall and
        per-signal scores across dashboard updates. A score that becomes
        unavailable drops its average, so it restarts from the next value.
        Display only: the badge comes from the fused result."""
        alpha = DASHBOARD_SCORE_EMA_ALPHA

        def smooth(key, value):
            if value is None:
                self.dashboard_ema.pop(key, None)
                return None
            previous = self.dashboard_ema.get(key)
            value = value if previous is None else previous + alpha * (value - previous)
            self.dashboard_ema[key] = value
            return round(value, 2)

        signals = {
            name: {**entry, "score": smooth(name, entry.get("score"))}
            for name, entry in (dashboard.get("signals") or {}).items()
        }
        return {
            **dashboard,
            "overall": smooth("overall", dashboard.get("overall")),
            "signals": signals,
        }

    def _held(self, name, value, fresh, now):
        """value when fresh; else the last fresh value for up to
        SIGNAL_HOLD_SECONDS (missing data, not a failure); else None."""
        if fresh and value is not None:
            self.held_signals[name] = (value, now)
            return value
        held = self.held_signals.get(name)
        if held is not None and now - held[1] <= SIGNAL_HOLD_SECONDS:
            return held[0]
        self.held_signals.pop(name, None)
        return None

    def appearance_due(self, now):
        return self.appearance_enabled and (
            self.last_appearance_monotonic is None
            or now - self.last_appearance_monotonic >= APPEARANCE_SAMPLE_SECONDS
        )

    async def update_appearance(self, frame_bgr, landmarks, now):
        """Add one frame to the appearance buffer and rescore it."""
        self.appearance_frames = [
            *self.appearance_frames,
            {"image_bgr": frame_bgr, "landmarks": landmarks, "timestamp": now},
        ][-APPEARANCE_LIVE_FRAMES:]
        self.appearance_score = await asyncio.to_thread(
            appearance.appearance_score,
            list(self.appearance_frames),
            self.appearance_features,
        )

    def face_recheck_due(self, now):
        return self.face_recheck_reason(now) is not None

    def face_recheck_reason(self, now):
        """Why a face re-check should start now: a pending identity cue
        ("face_jump", "reappeared", "face_count", "geometry"), "interval",
        or None (not due, disabled, no template, another re-check running,
        a liveness check running or just ended)."""
        evidence = (self.member or {}).get("trust_evidence")
        if not (
            FACE_RECHECK_SECONDS > 0
            and not _face_recheck_in_flight
            and self.enrolled_encoding is not None
            and isinstance(evidence, dict)
            and evidence.get("face_threshold") is not None
        ):
            return None
        if self.check_phase() == "active" or (
            self.check_ended_monotonic is not None
            and now - self.check_ended_monotonic < FACE_RECHECK_AFTER_CHECK_GRACE_SECONDS
        ):
            return None
        pending = self.pending_face_trigger
        if pending is not None:
            reason, since = pending
            if now - since > FACE_TRIGGER_PENDING_SECONDS:
                self.pending_face_trigger = None
            elif (
                self.last_trigger_recheck_monotonic is None
                or now - self.last_trigger_recheck_monotonic >= FACE_TRIGGER_MIN_GAP_SECONDS
            ):
                return reason
        if (
            self.last_face_check_monotonic is None
            or now - self.last_face_check_monotonic >= FACE_RECHECK_SECONDS
        ):
            return "interval"
        return None

    def note_identity_cues(self, now, face_count, cues):
        """Feed one analysed frame's face count and identity cues
        (_identity_cues). Arms a pending re-check trigger and returns its
        reason when the frame suggests a different person may be on camera,
        else None. face_count None means unknown (the frame is ignored)."""
        if face_count is None:
            return None
        reason = None
        if face_count == 0:
            if self.cue_absent_since is None:
                self.cue_absent_since = now
            self.cue_face_count = 0
            return None
        if face_count >= 2:
            if self.cue_face_count is not None and self.cue_face_count < 2:
                # Checked once a single face is back (dlib needs one face).
                self.pending_face_trigger = ("face_count", now)
            self.cue_face_count = face_count
            self.cue_absent_since = None
            return None
        box = (cues or {}).get("box")
        signature = (cues or {}).get("signature")
        if self.cue_face_count is not None and self.cue_face_count >= 2:
            reason = "face_count"
        elif (
            self.cue_absent_since is not None
            and now - self.cue_absent_since >= FACE_REAPPEAR_MIN_ABSENT_SECONDS
        ):
            reason = "reappeared"
        elif (
            self.cue_box is not None
            and box is not None
            and cv_engine.face_box_jumps([self.cue_box, box])
        ):
            reason = "face_jump"
        else:
            change = geometry_change(self.checked_signature, signature)
            if change is not None and change >= FACE_GEOMETRY_TRIGGER:
                reason = "geometry"
        self.cue_face_count = 1
        self.cue_absent_since = None
        if box is not None:
            self.cue_box = box
        if reason is not None:
            self.pending_face_trigger = (reason, now)
            if reason == "geometry":
                # One re-check per change, not one per frame until it runs.
                self.checked_signature = signature
        return reason

    def start_face_recheck(self, now, reason, frame, landmarks, signature=None):
        """Mark the re-check started (interval and cue clocks) and spawn it."""
        self.last_face_check_monotonic = now
        since = now
        if reason != "interval":
            if self.pending_face_trigger is not None:
                since = self.pending_face_trigger[1]
            self.last_trigger_recheck_monotonic = now
            self.pending_face_trigger = None
        return self.room_monitor.spawn(
            self.recheck_face(
                frame, landmarks, trigger=reason, signature=signature,
                trigger_since=since,
            )
        )

    async def recheck_face(
        self, frame, landmarks, trigger="interval", signature=None, trigger_since=None,
    ):
        """Refresh trust_evidence.face_distance from one live frame.
        trigger is why it ran (FACE_RECHECK trigger=...); signature is the
        frame's geometry signature, kept as the last checked one."""
        global _face_recheck_in_flight
        if _face_recheck_in_flight:
            return
        evidence = (self.member or {}).get("trust_evidence")
        if not isinstance(evidence, dict):
            return
        _face_recheck_in_flight = True
        try:
            distance, status, detail = await asyncio.to_thread(
                _face_recheck_sample, frame, landmarks, self.enrolled_encoding
            )
        except Exception:
            logger.exception(
                "In-call face re-check failed room=%s participant=%s.",
                self.room_id,
                self.identity,
            )
            return
        finally:
            _face_recheck_in_flight = False
        if distance is None:
            if status in {"not_frontal", "no_box", "occluded"}:
                if trigger != "interval" and self.pending_face_trigger is None:
                    # The cue still needs a usable frame: keep it pending.
                    self.pending_face_trigger = (
                        trigger,
                        time.monotonic() if trigger_since is None else trigger_since,
                    )
                    self.last_trigger_recheck_monotonic = (
                        time.monotonic() - FACE_TRIGGER_MIN_GAP_SECONDS
                        + FACE_RECHECK_RETRY_SECONDS / 2.0
                    )
                if self.last_face_check_monotonic:
                    # Nothing was encoded: try another frame soon.
                    self.last_face_check_monotonic = (
                        time.monotonic() - FACE_RECHECK_SECONDS + FACE_RECHECK_RETRY_SECONDS
                    )
        elif signature is not None:
            self.checked_signature = signature
        threshold = evidence.get("face_threshold")
        kind = None
        if distance is not None:
            if not self.face_distances:
                seed = _finite(evidence.get("face_distance"))
                if seed is not None and evidence.get("face_source") != "recheck":
                    self.face_distances.append(seed)  # the join distance
            self.face_distances, used_distance, kind = (
                verification_fusion.next_face_distance(
                    self.face_distances,
                    distance,
                    threshold,
                    current=evidence.get("face_distance"),
                    samples=FACE_RECHECK_MEDIAN_SAMPLES,
                )
            )
            evidence["face_distance"] = used_distance
            evidence["face_source"] = "recheck"
            evidence["face_checked_at"] = time.time()
            limit = _finite(threshold)
            evidence["face_recheck_mismatch"] = (
                limit is not None and used_distance >= limit
            )
            if kind == verification_fusion.FACE_RECHECK_MISMATCH:
                self.face_mismatch_pending = True
        # One line per sample, measured or not: this sample's distance and
        # score, the distance now used (median, single or mismatch: reason)
        # and its score, encoder, template, frame / face size, faces found
        # (the monitor only passes single-face frames here) and pose.
        used = _finite(evidence.get("face_distance")) if distance is not None else None
        logger.info(
            "FACE_RECHECK room=%s participant=%s status=%s distance=%s "
            "threshold=%s face_match_score=%s median_distance=%s median_score=%s "
            "samples=%d reason=%s encoder=%s template=%s faces=1 frame=%s "
            "face_box=%s yaw=%s pitch=%s hand_overlap=%s trigger=%s",
            self.room_id, self.identity, status, _log_value(distance),
            _log_value(threshold, 2),
            _log_value(verification_fusion.face_match_score(distance, threshold), 2),
            _log_value(used),
            _log_value(verification_fusion.face_match_score(used, threshold), 2),
            len(self.face_distances), kind or "N/A", FACE_ENCODER_LABEL,
            self.template_label,
            _log_size(detail["frame"]), _log_size(detail["box"]),
            _log_value(detail["yaw"], 3), _log_value(detail["pitch"], 3),
            _log_value(detail.get("hand"), 2), trigger,
        )
        if kind == verification_fusion.FACE_RECHECK_MISMATCH:
            # Show the drop now, not at the next periodic publish.
            try:
                await self.room_monitor.service.publish(self.summary())
            except Exception:
                logger.exception(
                    "Publishing after a face mismatch failed room=%s participant=%s.",
                    self.room_id, self.identity,
                )

    def note_genconvit_skip(self, quality):
        """Count a frame the GenConViT gate rejected; log at most one line
        per 10 s per participant with its size and sharpness."""
        self.genconvit_skips += 1
        now = time.monotonic()
        if self.last_genconvit_skip_log is not None and now - self.last_genconvit_skip_log < 10.0:
            return
        self.last_genconvit_skip_log = now
        logger.info(
            "GENCONVIT_SKIP room=%s participant=%s reason=%s frame=%s face=%s "
            "sharpness=%s min_face_px=%d min_sharpness=%.1f skipped=%d fallback=%d",
            self.room_id, self.identity, quality.get("reason"),
            _log_size(quality.get("frame")), _log_size(quality.get("face")),
            _log_value(quality.get("sharpness"), 1),
            quality.get("min_face_px", GENCONVIT_MIN_FACE_PX),
            GENCONVIT_MIN_SHARPNESS, self.genconvit_skips, self.genconvit_fallback_stage,
        )

    def genconvit_judge(self, quality, now):
        """The gate verdict for one GenConViT frame, with the fallback:
        quality as the normal gate judged it, or re-judged against the
        fallback minimum (stage 1, after GENCONVIT_FALLBACK_AFTER_SECONDS
        without a frame sent; it stays until a frame passes the normal gate)
        or the floor (stage 2, after GENCONVIT_FLOOR_AFTER_SECONDS)."""
        if quality.get("ok"):
            if self.genconvit_fallback_stage:
                logger.info(
                    "GENCONVIT_FALLBACK room=%s participant=%s state=off "
                    "reason=normal_gate_passed face=%s",
                    self.room_id, self.identity, _log_size(quality.get("face")),
                )
            self.genconvit_fallback_stage = 0
            return quality
        since = self.genconvit_last_sent_monotonic
        if since is None:
            since = self.track_started_monotonic if self.track_started_monotonic is not None else now
        waited = now - since
        stage = (
            2 if waited >= GENCONVIT_FLOOR_AFTER_SECONDS
            else 1 if waited >= GENCONVIT_FALLBACK_AFTER_SECONDS or self.genconvit_fallback_stage
            else 0
        )
        if stage == 0:
            return quality
        if stage > self.genconvit_fallback_stage:
            logger.info(
                "GENCONVIT_FALLBACK room=%s participant=%s state=on stage=%d "
                "waited_s=%.1f reason=%s frame=%s face=%s sharpness=%s "
                "min_face_px=%d upscale_to=%dx%d",
                self.room_id, self.identity, stage, waited, quality.get("reason"),
                _log_size(quality.get("frame")), _log_size(quality.get("face")),
                _log_value(quality.get("sharpness"), 1),
                GENCONVIT_FALLBACK_MIN_FACE_PX if stage == 1 else GENCONVIT_FLOOR_MIN_FACE_PX,
                *GENCONVIT_INPUT_SIZE,
            )
        self.genconvit_fallback_stage = stage
        judged = (
            genconvit_gate(quality, GENCONVIT_FALLBACK_MIN_FACE_PX)
            if stage == 1
            else genconvit_gate(quality, GENCONVIT_FLOOR_MIN_FACE_PX, 0.0)
        )
        judged["fallback"] = stage
        return judged

    def note_genconvit_sent(self, now):
        self.genconvit_last_sent_monotonic = now
        if self.genconvit_fallback_stage == 2:
            # The floor was needed once; the next frame tries stage 1 again.
            self.genconvit_fallback_stage = 1

    def note_delivered_size(self, size, now, changed=False):
        """Track the delivered resolution. Below the best seen on this track
        (a lower simulcast layer), ask again for the HIGH layer at most every
        LAYER_REQUEST_MIN_INTERVAL_SECONDS. Logs TRACK_LAYER_REQUEST when the
        size just changed."""
        if not size or not all(isinstance(v, int) and v > 0 for v in size):
            return False
        best = self.best_size
        if best is None or size[0] * size[1] >= best[0] * best[1]:
            self.best_size = size
            return False
        if self.publication is None or (
            self.last_layer_request_monotonic is not None
            and now - self.last_layer_request_monotonic < LAYER_REQUEST_MIN_INTERVAL_SECONDS
        ):
            return False
        self.last_layer_request_monotonic = now
        sent = livekit_media.request_high_quality(
            self.publication, width=best[0], height=best[1],
        )
        if changed:
            logger.info(
                "TRACK_LAYER_REQUEST room=%s participant=%s track=%s delivered=%s "
                "best=%s requested=HIGH sent=%s",
                self.room_id, self.identity, self.track_sid, _log_size(size),
                _log_size(best), sent,
            )
        return sent

    def check_phase(self):
        """"active" while this participant's check runs, "expired" when its
        deadline passed without it ending, else None."""
        member = self.member or {}
        if not member.get("check_in_progress"):
            return None
        return "active" if rooms.check_active(member) else "expired"

    def track_check_pause(self, now):
        """True while a check runs. Its duration is taken out of the
        behavioural staleness clocks when it ends, so a check neither ages
        out the last assessment nor reads as a camera gap. The 15 s
        verification window (track_started_monotonic) is never touched."""
        active = self.check_phase() == "active"
        if active and self.check_paused_monotonic is None:
            self.check_paused_monotonic = now
        elif not active and self.check_paused_monotonic is not None:
            paused = max(0.0, now - self.check_paused_monotonic)
            self.check_paused_monotonic = None
            self.check_ended_monotonic = now
            if self.last_assessed_monotonic is not None:
                self.last_assessed_monotonic += paused
            if self.last_valid_monotonic is not None:
                self.last_valid_monotonic += paused
        return active

    def verification(self):
        """Fused result over the signals available right now.

        While a check runs, the last result from before it is returned
        unchanged, marked check_in_progress (the outgoing video is a held
        frame, nothing new can be judged). Past the check's deadline
        without a result, the check counts as a failed liveness attempt
        until the server resolves it."""
        now = time.monotonic()
        self.track_check_pause(now)
        phase = self.check_phase()
        if phase == "active":
            if self.held_fused is None:
                self.held_fused = self.last_fused or self._fuse(now)
            return {**self.held_fused, "check_in_progress": True}
        self.held_fused = None
        self.last_fused = self._fuse(now, check_expired=phase == "expired")
        return self.last_fused

    def _bypass_holds(self):
        """After a mismatching face re-check: drop the fused smoothing and
        verdict hold, the held behavioural / GenConViT values and the
        dashboard averages, so nothing from before carries the old face."""
        self.face_mismatch_pending = False
        self.score_stabilizer.reset()
        self.held_signals = {}
        self.dashboard_ema = {}
        self.last_dashboard_monotonic = float("-inf")

    def _baseline_trusted(self):
        """Whether frames right now may adapt the behavioural baseline: the
        face matches the template well and the latest liveness check
        passed (no mismatch / failure override)."""
        evidence = (self.member or {}).get("trust_evidence")
        if not isinstance(evidence, dict):
            return False
        signals, overrides = verification_fusion.evidence_inputs(evidence)
        outcomes = evidence.get("liveness_outcomes") or []
        return (
            not any(overrides.values())
            and signals["face_match"] is not None
            and signals["face_match"] >= verification_fusion.GENCONVIT_FACE_MATCH_MIN
            and bool(outcomes)
            and _finite(outcomes[-1]) == 1.0
        )

    def risk_baseline(self):
        """The baseline live frames are assessed against: the enrolled one,
        or after the first seconds the call-adapted one."""
        if self.baseline_status != "established":
            return None
        return self.baseline_adapter.baseline(_baseline_for_risk(self.baseline_load))

    def note_behavioral_frame(self, now, measurements):
        """Feed one valid frame to the baseline adapter; close its window
        when due."""
        if self.baseline_status != "established":
            return
        self.baseline_adapter.observe(now, measurements, self._baseline_trusted())
        if self.baseline_adapter.due(now):
            status = self.baseline_adapter.finish(_baseline_for_risk(self.baseline_load))
            logger.info(
                "BEHAVIORAL_BASELINE room=%s participant=%s status=%s shifts=%s",
                self.room_id, self.identity, status,
                ",".join(
                    f"{key}:{old:.4f}->{new:.4f}(n={count})"
                    for key, (old, new, count) in sorted(self.baseline_adapter.shifts.items())
                ) or "none",
            )

    def log_behavioral_score(self, risk, now):
        """BEHAVIORAL_SCORE: the deviation, its score, the conditions
        tolerance and each feature's deviation and share of the mean."""
        if (
            self.last_behavioral_log is not None
            and now - self.last_behavioral_log < SCORE_LOG_INTERVAL_SECONDS
        ):
            return
        self.last_behavioral_log = now
        deviation = _finite(risk.get("risk"))
        details = {
            name: detail
            for name, detail in (risk.get("feature_details") or {}).items()
            if detail.get("usable")
        }
        count = max(1, len(details))
        conditions = risk.get("conditions") or {}
        logger.info(
            "BEHAVIORAL_SCORE room=%s participant=%s deviation=%s score=%s "
            "status=%s baseline=%s tolerance=%s face_px=%s face_luma=%s "
            "features=%s contributions=%s",
            self.room_id, self.identity, _log_value(deviation, 3),
            _log_value(verification_fusion.behavioral_score(deviation, risk.get("status")), 3),
            risk.get("status"),
            "adapted" if self.baseline_adapter.status == BASELINE_ADAPTED else "enrolled",
            _log_value(_finite(risk.get("tolerance")), 2),
            _log_value(_finite(conditions.get("face_px")), 0),
            _log_value(_finite(conditions.get("face_luma")), 0),
            ",".join(
                f"{name.split('.')[-1]}:{_finite(d.get('raw_deviation')) or 0.0:.3f}"
                f"->{_finite(d.get('deviation')) or 0.0:.3f}"
                for name, d in sorted(details.items())
            ) or "none",
            ",".join(
                f"{name.split('.')[-1]}:{(_finite(d.get('deviation')) or 0.0) / count:.3f}"
                for name, d in sorted(details.items())
            ) or "none",
        )

    def _genconvit_signal(self, raw, evidence, face_match, liveness, now):
        """Liveness-aware GenConViT value; logs GENCONVIT_SCORE."""
        passed_at = _finite((evidence or {}).get("liveness_passed_at"))
        age = None if passed_at is None else max(0.0, time.time() - passed_at)
        adjusted, applied = verification_fusion.liveness_adjusted_genconvit(
            raw, liveness, face_match, age
        )
        if raw is not None and (
            applied != self.genconvit_blend_logged
            or self.last_genconvit_log is None
            or now - self.last_genconvit_log >= SCORE_LOG_INTERVAL_SECONDS
        ):
            self.last_genconvit_log = now
            self.genconvit_blend_logged = applied
            logger.info(
                "GENCONVIT_SCORE room=%s participant=%s raw=%s adjusted=%s "
                "liveness_conf=%s face_match=%s liveness_age=%s applied=%s",
                self.room_id, self.identity, _log_value(raw, 3),
                _log_value(adjusted, 3), _log_value(liveness, 2),
                _log_value(face_match, 2), _log_value(age, 0), applied,
            )
        return adjusted

    def _fuse(self, now, check_expired=False):
        if self.face_mismatch_pending:
            self._bypass_holds()
        behavioral = None
        # Without an established baseline there is nothing to deviate from:
        # the signal is left out (weights renormalize over the rest), never
        # scored as a neutral value.
        if (
            self.baseline_status == "established"
            and self.last_assessed_risk is not None
            and self.last_assessed_monotonic is not None
            and now - self.last_assessed_monotonic
            <= verification_fusion.BEHAVIORAL_SIGNAL_MAX_AGE_SECONDS
        ):
            behavioral = verification_fusion.behavioral_score(
                _finite(self.last_assessed_risk.get("risk")),
                self.last_assessed_risk.get("status"),
            )
        # A gap in behavioural or GenConViT data (no fresh frames, a skipped
        # sample) keeps the last good value for SIGNAL_HOLD_SECONDS instead
        # of dropping the signal and renormalising the score around it.
        behavioral = self._held(
            "behavioral",
            behavioral,
            behavioral is not None,
            now,
        ) if self.baseline_status == "established" else None
        genconvit = self._held(
            "genconvit",
            self.room_monitor.service.deepfake_worker.advisory_consistency(
                self.room_id, self.identity
            ),
            True,
            now,
        )
        evidence = (self.member or {}).get("trust_evidence")
        evidence_signals, overrides = verification_fusion.evidence_inputs(evidence)
        genconvit = self._genconvit_signal(
            genconvit,
            evidence if isinstance(evidence, dict) else None,
            evidence_signals["face_match"],
            evidence_signals["liveness"],
            now,
        )
        deviation_reason, _details = self.deviation_reason()
        window_elapsed = (
            None
            if self.track_started_monotonic is None
            else now - self.track_started_monotonic
        )
        identity_status = (self.member or {}).get("identity_verification_status")
        fused = verification_fusion.fuse_verification(
            identity_status,
            {
                "face_match": evidence_signals["face_match"],
                "behavioral": behavioral,
                "genconvit": genconvit,
                "liveness": evidence_signals["liveness"],
                "appearance": self.appearance_score,
            },
            window_elapsed,
            baseline_unavailable_reason=(
                deviation_reason
                if deviation_reason in verification_fusion.BASELINE_UNAVAILABLE_REASONS
                else None
            ),
            **{**overrides, **({"liveness_failed": True} if check_expired else {})},
        )
        fused = self.score_stabilizer.apply(fused, now)
        if fused["status"] != self._logged_verification:
            previous = self._logged_verification
            self._logged_verification = fused["status"]
            logger.warning(
                "Verification result room=%s participant=%s status=%s "
                "previous=%s reason=%s raw_score=%s smoothed_score=%s "
                "available_weight=%.2f signals=%s.",
                self.room_id,
                self.identity,
                fused["status"],
                previous or "none",
                fused["reason"],
                _log_value(fused.get("raw_score"), 3),
                _log_value(fused.get("score"), 3),
                fused["available_weight"],
                fused["signals_used"],
            )
        verification_log.verification_csv.record(
            room_id=self.room_id,
            member_id=self.identity,
            fused=fused,
            window_elapsed_seconds=window_elapsed,
            identity_status=identity_status,
            baseline_status=self.baseline_status,
        )
        return fused

    def deviation_reason(self):
        # During a check the age stops at the check's start (no frames are
        # analysed then, by design).
        reference = (
            self.check_paused_monotonic
            if self.check_paused_monotonic is not None
            else time.monotonic()
        )
        age = (
            None
            if self.last_valid_monotonic is None
            else reference - self.last_valid_monotonic
        )
        return deviation_unavailable_reason(
            user_found=self.user_found,
            baseline_status=self.baseline_status,
            baseline_reason_codes=(self.baseline_load or {}).get("reason_codes"),
            last_valid_age_seconds=age,
            risk=self.latest_risk,
            track_status=self.video_track_status,
            quality_reasons=tuple(self.latest_signal_quality.get("reasons") or ()),
        )

    def _log_deviation_reason(self, reason, details):
        key = (reason,)
        if key == self._logged_deviation_reason:
            return
        self._logged_deviation_reason = key
        if reason is None:
            logger.warning(
                "Behavioral deviation available room=%s participant=%s.",
                self.room_id,
                self.identity,
            )
            return
        # baseline_log_detail is the stored establishment_reasons of the
        # enrollment recompute. For an established baseline they describe
        # the newest enrollment data only (the preserved feature snapshot is
        # what the live path uses), so there they are history, not the cause.
        logger.warning(
            "Behavioral deviation unavailable room=%s participant=%s "
            "reason=%s details=%s baseline_status=%s%s.",
            self.room_id,
            self.identity,
            reason,
            details,
            self.baseline_status,
            ""
            if self.baseline_status == "established"
            else f" baseline_detail={self.baseline_log_detail}",
        )

    async def start_track(self, track):
        if self.track_sid == track.sid and self.stream_task is not None:
            return
        await self.stop_track()
        self.behavioral_state = {}
        self.last_media_timestamp_us = None
        self.last_frame_hash = None
        self.last_analysis_monotonic = 0.0
        self.latest_measurements = None
        self.latest_risk = None
        self.latest_signal_quality = {
            "status": "insufficient_data",
            "valid_frames": 0,
            "invalid_frames": 0,
            "duplicate_frames": 0,
            "observation_duration_ms": 0.0,
            "reasons": [],
        }
        self.face_tracker = await self._open_face_tracker()
        self.track = track
        self.track_sid = track.sid
        self.track_started_monotonic = time.monotonic()
        self.last_assessed_risk = None
        self.last_assessed_monotonic = None
        # Each camera track adapts the baseline afresh to its own conditions.
        self.baseline_adapter.reset(self.track_started_monotonic)
        # A new camera track never inherits held values from the old one.
        self.held_signals = {}
        self.genconvit_skips = 0
        self.genconvit_last_sent_monotonic = None
        self.genconvit_fallback_stage = 0
        self.best_size = None
        self.last_layer_request_monotonic = None
        # Cues from the old track never trigger on the new one.
        self.cue_box = None
        self.cue_face_count = None
        self.cue_absent_since = None
        self.pending_face_trigger = None
        self.room_monitor.service.deepfake_worker.register_track(
            self.room_id,
            self.identity,
            track.sid,
        )
        self.video_track_status = "subscribed"
        self.stream_task = self.room_monitor.spawn(self._consume_track(track))
        await self.room_monitor.service.publish(self.summary())

    async def _open_face_tracker(self):
        try:
            return await asyncio.to_thread(FACE_TRACKER_FACTORY)
        except Exception:
            # Monitoring still works on the shared instance, just without
            # per-stream tracking isolation.
            logger.exception(
                "Could not create a per-stream face tracker room=%s participant=%s; "
                "falling back to the shared Face Mesh.",
                self.room_id,
                self.identity,
            )
            return None

    async def stop_track(self):
        task = self.stream_task
        track_sid = self.track_sid
        face_tracker = self.face_tracker
        self.face_tracker = None
        self.stream_task = None
        self.track = None
        self.track_sid = None
        self.last_valid_monotonic = None
        self.track_started_monotonic = None
        self.last_assessed_risk = None
        self.last_assessed_monotonic = None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if face_tracker is not None:
            # Waits for an in-flight frame on the worker thread, if any.
            await asyncio.to_thread(face_tracker.close)
        if track_sid is not None:
            self.room_monitor.service.deepfake_worker.clear_track(
                self.room_id,
                self.identity,
                track_sid,
            )

    async def _consume_track(self, track):
        face_tracker = self.face_tracker
        # Newest frame only, native format, converted off the loop when it
        # is analysed (livekit_media: fixes the native queue overflow).
        stream = livekit_media.open_video_stream(track)
        self.room_monitor.streams.add(stream)
        received_size = None
        try:
            while self.track_sid == track.sid:
                try:
                    frame_event = await asyncio.wait_for(
                        stream.__anext__(),
                        timeout=TRACK_FRAME_TIMEOUT_SECONDS,
                    )
                except asyncio.TimeoutError:
                    self.video_track_status = "no_frames"
                    self.latest_measurements = None
                    self.latest_risk = None
                    self.latest_signal_quality = {
                        **self.latest_signal_quality,
                        "status": "unavailable",
                        "reasons": ["no_recent_frames"],
                    }
                    await self.room_monitor.service.publish(self.summary())
                    continue
                size = (
                    getattr(frame_event.frame, "width", None),
                    getattr(frame_event.frame, "height", None),
                )
                size_changed = False
                if all(isinstance(v, int) for v in size) and size != received_size:
                    # The resolution LiveKit delivers (before any downscale
                    # for analysis): on the first frame and on every change.
                    logger.info(
                        "TRACK_RESOLUTION room=%s participant=%s track=%s "
                        "width=%d height=%d previous=%s",
                        self.room_id, self.identity, track.sid, size[0], size[1],
                        _log_size(received_size),
                    )
                    received_size = size
                    size_changed = True
                # A lower layer than this track has delivered: ask for HIGH
                # again (rate-limited), not only at subscription time.
                self.note_delivered_size(size, time.monotonic(), changed=size_changed)
                stale_timestamp = (
                    self.last_media_timestamp_us is not None
                    and frame_event.timestamp_us <= self.last_media_timestamp_us
                )
                if not stale_timestamp:
                    self.last_media_timestamp_us = frame_event.timestamp_us
                now = time.monotonic()
                if now - self.last_analysis_monotonic < ANALYSIS_INTERVAL_SECONDS:
                    continue
                self.last_analysis_monotonic = now
                if self.track_check_pause(now):
                    # Check in progress: the participant's outgoing video is
                    # a held frame. Nothing is analysed: no behaviour, no
                    # GenConViT sample, no face re-check. The held result is
                    # still published so the room sees the check.
                    self.video_track_status = "subscribed"
                    self.latest_frame_at = datetime.now(timezone.utc).isoformat()
                    if now - self.last_publish_monotonic >= SUMMARY_PUBLISH_INTERVAL_SECONDS:
                        self.last_publish_monotonic = now
                        await self.room_monitor.service.publish(self.summary())
                    continue
                frame_hash = hashlib.sha256(frame_event.frame.data).hexdigest()
                frame_id = f"{track.sid}:{frame_event.timestamp_us}"
                timestamp_ms = now * 1000.0
                deepfake_sample_due = (
                    self.room_monitor.service.deepfake_worker.should_sample(
                        self.room_id, self.identity, track.sid
                    )
                )
                deepfake_due = (
                    deepfake_sample_due
                    and not stale_timestamp
                    and frame_hash != self.last_frame_hash
                )
                if deepfake_sample_due and not deepfake_due:
                    self.room_monitor.service.deepfake_worker.record_dropped_observation(
                        self.room_id,
                        self.identity,
                        track.sid,
                    )
                try:
                    if stale_timestamp:
                        _observation, snapshot = await run_bounded_frame_work(
                            _record_rejected_frame,
                            self.behavioral_state,
                            timestamp_ms,
                            frame_id,
                            frame_hash,
                        )
                        result = {
                            "valid": False,
                            "reason": "stale_media_timestamp",
                            "snapshot": snapshot,
                            "measurements": None,
                            "risk": None,
                        }
                    elif frame_hash == self.last_frame_hash:
                        _observation, snapshot = await run_bounded_frame_work(
                            _record_rejected_frame,
                            self.behavioral_state,
                            timestamp_ms,
                            frame_id,
                            frame_hash,
                        )
                        result = {
                            "valid": False,
                            "reason": "duplicate_frame_content",
                            "snapshot": snapshot,
                            "measurements": None,
                            "risk": None,
                        }
                    else:
                        appearance_due = self.appearance_due(now)
                        frame_work_args = (
                            frame_event.frame,
                            self.behavioral_state,
                            self.baseline_load,
                            timestamp_ms,
                            frame_id,
                            frame_hash,
                        )
                        result = await run_bounded_frame_work(
                            process_livekit_video_frame,
                            *frame_work_args,
                            deepfake_due,
                            face_tracker,
                            self.enrollment_aspect,
                            # Always: references to the analysis frame (no
                            # copy), so an identity cue can be checked on the
                            # very frame that raised it.
                            True,
                            self.risk_baseline(),
                        )
                        if (
                            appearance_due
                            and result.get("valid")
                            and result.get("face_frame_bgr") is not None
                        ):
                            self.last_appearance_monotonic = now
                            self.room_monitor.spawn(
                                self.update_appearance(
                                    result["face_frame_bgr"],
                                    result["face_landmarks"],
                                    now,
                                )
                            )
                        self.note_identity_cues(
                            now, result.get("face_count"), result.get("identity_cues"),
                        )
                        face_reason = self.face_recheck_reason(now)
                        if (
                            face_reason is not None
                            and result.get("valid")
                            and result.get("face_frame_bgr") is not None
                        ):
                            self.start_face_recheck(
                                now,
                                face_reason,
                                result["face_frame_bgr"],
                                result["face_landmarks"],
                                (result.get("identity_cues") or {}).get("signature"),
                            )
                except FrameProcessingBusy:
                    self.video_track_status = "processing_limited"
                    continue
                except (RuntimeError, ValueError, cv2.error):
                    logger.exception(
                        "LiveKit frame analysis failed room=%s participant=%s track=%s.",
                        self.room_id,
                        self.identity,
                        track.sid,
                    )
                    self.last_frame_hash = frame_hash
                    self.video_track_status = "analysis_unavailable"
                    self.latest_measurements = None
                    self.latest_risk = {
                        "status": "insufficient",
                        "risk": None,
                        "coverage": 0.0,
                        "reason_codes": ["analysis_error"],
                    }
                    self.latest_signal_quality = {
                        **self.latest_signal_quality,
                        "status": "unavailable",
                        "reasons": ["analysis_error"],
                    }
                    if deepfake_due:
                        self.room_monitor.service.deepfake_worker.record_invalid_observation(
                            self.room_id,
                            self.identity,
                            track.sid,
                        )
                    self.latest_frame_at = datetime.now(timezone.utc).isoformat()
                    if now - self.last_publish_monotonic >= SUMMARY_PUBLISH_INTERVAL_SECONDS:
                        self.last_publish_monotonic = now
                        await self.room_monitor.service.publish(self.summary())
                    continue

                self.last_frame_hash = frame_hash
                self.video_track_status = "subscribed"
                self.latest_frame_at = datetime.now(timezone.utc).isoformat()
                if deepfake_due:
                    deepfake_frame = result.get("deepfake_frame_bgr")
                    deepfake_landmarks = result.get("deepfake_landmarks")
                    deepfake_quality = result.get("deepfake_quality") or {}
                    if deepfake_quality and deepfake_frame is not None:
                        deepfake_quality = self.genconvit_judge(deepfake_quality, now)
                    if (
                        result.get("valid")
                        and deepfake_frame is not None
                        and deepfake_landmarks is not None
                        and not deepfake_quality.get("ok", True)
                    ):
                        # Too small or blurry: not sent, and the sampling
                        # slot is not used up, so the next analysed frame
                        # (ANALYSIS_INTERVAL_SECONDS later) is tried.
                        self.note_genconvit_skip(deepfake_quality)
                    elif (
                        result.get("valid")
                        and deepfake_frame is not None
                        and deepfake_landmarks is not None
                    ):
                        submitted = self.room_monitor.service.deepfake_worker.submit_face_landmarks(
                            self.room_id,
                            self.identity,
                            track.sid,
                            frame_id,
                            deepfake_frame,
                            deepfake_landmarks,
                            quality={
                                **deepfake_quality,
                                "skipped_before": self.genconvit_skips,
                            },
                        )
                        self.genconvit_skips = 0
                        if submitted is not False:
                            self.note_genconvit_sent(now)
                    else:
                        self.room_monitor.service.deepfake_worker.record_invalid_observation(
                            self.room_id,
                            self.identity,
                            track.sid,
                        )
                snapshot = result.get("snapshot") or {}
                quality = snapshot.get("quality") or {}
                reasons = [result["reason"]] if result.get("reason") else []
                if result.get("valid"):
                    self.latest_measurements = result["measurements"]
                    self.note_behavioral_frame(now, result["measurements"])
                    self.last_valid_observation_at = self.latest_frame_at
                    self.last_valid_monotonic = now
                    self.latest_signal_quality = {
                        "status": "good",
                        "valid_frames": quality.get("valid_frames", 0),
                        "invalid_frames": quality.get("invalid_frames", 0),
                        "duplicate_frames": quality.get("duplicate_frames", 0),
                        "observation_duration_ms": quality.get(
                            "observation_duration_ms", 0.0
                        ),
                        "reasons": [],
                    }
                    if result.get("risk") is not None:
                        self.latest_risk = result["risk"]
                        if result["risk"].get("status") in {
                            "low_risk",
                            "elevated_risk",
                        }:
                            self.last_assessed_risk = result["risk"]
                            self.last_assessed_monotonic = now
                            self.log_behavioral_score(result["risk"], now)
                else:
                    self.latest_measurements = None
                    self.latest_signal_quality = {
                        "status": "insufficient_data",
                        "valid_frames": quality.get("valid_frames", 0),
                        "invalid_frames": quality.get("invalid_frames", 0),
                        "duplicate_frames": quality.get("duplicate_frames", 0),
                        "observation_duration_ms": quality.get(
                            "observation_duration_ms", 0.0
                        ),
                        "reasons": reasons,
                    }
                    self.latest_risk = {
                        "status": "insufficient",
                        "risk": None,
                        "coverage": 0.0,
                        "reason_codes": reasons or ["insufficient_observation"],
                    }

                if now - self.last_publish_monotonic >= SUMMARY_PUBLISH_INTERVAL_SECONDS:
                    self.last_publish_monotonic = now
                    await self.room_monitor.service.publish(self.summary())
        finally:
            self.room_monitor.streams.discard(stream)
            await stream.aclose()


class RoomMonitor:
    def __init__(self, service, room_id):
        self.service = service
        self.room_id = room_id
        self.identity = f"{MONITOR_IDENTITY_PREFIX}{room_id}"
        self.room = rtc.Room()
        self.loop = None
        self.connected = False
        self.connection_attempted = False
        self.closing = False
        self.tasks = set()
        self.streams = set()
        self.pipelines = {}
        self.active_track_sids = {}
        self.requested_publications = {}
        self.pending_publications = {}
        self.latest = {}

    def spawn(self, coroutine):
        task = self.loop.create_task(coroutine)
        self.tasks.add(task)
        task.add_done_callback(self._task_done)
        return task

    def _task_done(self, task):
        self.tasks.discard(task)
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            logger.error(
                "LiveKit monitoring task failed room=%s (%s).",
                self.room_id,
                type(error).__name__,
                exc_info=(type(error), error, error.__traceback__),
            )

    def _schedule(self, coroutine):
        self.loop.call_soon_threadsafe(self.spawn, coroutine)

    def _register_room_handlers(self):
        # Argument order follows what livekit.rtc.Room._on_room_event emits
        # (livekit 1.1.7). It is NOT uniform: every track event passes
        # (publication, participant) except track_muted / track_unmuted,
        # which pass (participant, publication).
        # tests/test_livekit_monitoring.py derives the order from the
        # installed SDK source and drives these lambdas through a real
        # rtc.EventEmitter, so a mismatch fails there.
        self.room.on(
            "track_published",
            lambda publication, participant: self._schedule(
                self._on_track_published(publication, participant)
            ),
        )
        self.room.on(
            "track_subscribed",
            lambda track, publication, participant: self._schedule(
                self._on_track_subscribed(track, publication, participant)
            ),
        )
        self.room.on(
            "track_unsubscribed",
            lambda track, publication, participant: self._schedule(
                self._on_track_unsubscribed(publication, participant)
            ),
        )
        self.room.on(
            "track_unpublished",
            lambda publication, participant: self._schedule(
                self._on_track_unpublished(publication, participant)
            ),
        )
        self.room.on(
            "track_muted",
            lambda participant, publication: self._schedule(
                self._on_track_muted(publication, participant)
            ),
        )
        self.room.on(
            "track_unmuted",
            lambda participant, publication: self._schedule(
                self._on_track_unmuted(publication, participant)
            ),
        )
        self.room.on(
            "participant_connected",
            lambda participant: self._schedule(
                self._on_participant_connected(participant)
            ),
        )
        self.room.on(
            "participant_disconnected",
            lambda participant: self._schedule(
                self._on_participant_disconnected(participant)
            ),
        )
        self.room.on(
            "reconnecting",
            lambda: self._schedule(self._on_reconnecting()),
        )
        self.room.on(
            "reconnected",
            lambda: self._schedule(self._on_reconnected()),
        )

    async def start(self):
        self.loop = asyncio.get_running_loop()
        self._register_room_handlers()
        self.connection_attempted = True
        await self.room.connect(
            settings.livekit_url,
            self.service.worker_token(self.room_id, self.identity),
            # No dynacast and no adaptive stream (the SDK default, off) for the
            # monitor: it never renders, so nothing may shrink its layer.
            options=rtc.RoomOptions(auto_subscribe=False, dynacast=False),
        )
        self.connected = True

        room = rooms.get_room(self.room_id)
        if room is not None:
            for identity, member in list(room["members"].items()):
                await self._ensure_pipeline(identity, member)
        for participant in list(self.room.remote_participants.values()):
            await self._on_participant_connected(participant)

    def _is_monitor(self, participant):
        return participant.identity.startswith(MONITOR_IDENTITY_PREFIX)

    def _member(self, identity):
        room = rooms.get_room(self.room_id)
        return room["members"].get(identity) if room is not None else None

    async def _ensure_pipeline(self, identity, member=None):
        if identity.startswith(MONITOR_IDENTITY_PREFIX):
            return None
        member = member or self._member(identity)
        if member is None:
            return None
        pipeline = self.pipelines.get(identity)
        if pipeline is not None:
            pipeline.member = member
            return pipeline

        try:
            user = await asyncio.to_thread(
                users_collection.find_one,
                {"member_id": identity},
            )
        except PyMongoError:
            logger.exception(
                "Behavioral baseline lookup failed room=%s participant=%s.",
                self.room_id,
                identity,
            )
            baseline_status = "unavailable"
            baseline_load = {
                "status": "unavailable",
                "snapshot": None,
                "reason_codes": ["baseline_lookup_failed"],
            }
            user_found = True
            baseline_log_detail = []
            enrollment_aspect = FALLBACK_ENROLLMENT_FRAME_ASPECT
            enrolled_encoding = None
            appearance_features = {}
            template_label = "unmarked"
        else:
            user_found = isinstance(user, dict)
            profile = user.get("behavioral_profile") if user_found else None
            baseline_status, baseline_load = _profile_baseline(profile)
            if user is None:
                baseline_status = "missing"
            nested = profile.get("baseline") if isinstance(profile, dict) else None
            baseline_log_detail = [
                str(reason)[:64]
                for reason in (
                    nested.get("establishment_reasons")
                    if isinstance(nested, dict)
                    and isinstance(nested.get("establishment_reasons"), list)
                    else []
                )[:8]
            ]
            enrollment_aspect = _enrollment_aspect(profile, self.room_id, identity)
            try:
                enrolled_encoding = (
                    validate_face_encoding(user.get("face_encoding"))
                    if user_found and user.get("face_encoding") is not None
                    else None
                )
            except FaceEncodingError:
                enrolled_encoding = None
            # Legacy users have no appearance_features: {} and every
            # baseline appearance check is skipped for them.
            appearance_features = appearance.load_appearance_features(user)
            template_label = _template_label(user)

        pipeline = ParticipantPipeline(
            self,
            identity,
            member,
            baseline_status,
            baseline_load,
            user_found=user_found,
            baseline_log_detail=baseline_log_detail,
            enrollment_aspect=enrollment_aspect,
            enrolled_encoding=enrolled_encoding,
            appearance_features=appearance_features,
            template_label=template_label,
        )
        self.pipelines[identity] = pipeline
        await self.service.publish(pipeline.summary())
        return pipeline

    async def _on_participant_connected(self, participant):
        if self._is_monitor(participant):
            return
        pipeline = await self._ensure_pipeline(participant.identity)
        if pipeline is None:
            return
        for publication in list(participant.track_publications.values()):
            await self._on_track_published(publication, participant)

    async def _on_track_published(self, publication, participant):
        if self._is_monitor(participant):
            return
        if (
            publication.kind != rtc.TrackKind.KIND_VIDEO
            or publication.source != rtc.TrackSource.SOURCE_CAMERA
        ):
            return
        pipeline = await self._ensure_pipeline(participant.identity)
        if pipeline is None:
            return

        active_sid = self.active_track_sids.get(participant.identity)
        requested_sid = self.requested_publications.get(participant.identity)
        if (
            active_sid is None
            and requested_sid is None
            and len(self.requested_publications) >= MAX_MONITORED_PARTICIPANTS_PER_ROOM
        ):
            self.pending_publications[participant.identity] = publication
            pipeline.video_track_status = "analysis_capacity_limited"
            await self.service.publish(pipeline.summary())
            return
        publication.set_subscribed(True)
        livekit_media.request_high_quality(publication)
        self.requested_publications[participant.identity] = publication.sid

    async def _on_track_subscribed(self, track, publication, participant):
        if self._is_monitor(participant) or track.kind != rtc.TrackKind.KIND_VIDEO:
            return
        if publication.source != rtc.TrackSource.SOURCE_CAMERA:
            return
        pipeline = await self._ensure_pipeline(participant.identity)
        if pipeline is None:
            return
        # Again once subscribed: the layer request applies to a live
        # subscription (adaptive stream may have picked a small layer).
        livekit_media.request_high_quality(publication)
        self.requested_publications[participant.identity] = publication.sid
        self.active_track_sids[participant.identity] = track.sid
        self.pending_publications.pop(participant.identity, None)
        # For HIGH layer re-requests when the delivered size drops.
        pipeline.publication = publication
        await pipeline.start_track(track)

    async def _finish_track(self, identity, publication, status):
        sid = getattr(publication, "sid", None)
        if self.active_track_sids.get(identity) == sid:
            self.active_track_sids.pop(identity, None)
            self.requested_publications.pop(identity, None)
            pipeline = self.pipelines.get(identity)
            if pipeline is not None:
                await pipeline.stop_track()
                pipeline.video_track_status = status
                pipeline.latest_measurements = None
                pipeline.latest_risk = None
                pipeline.latest_signal_quality = {
                    "status": "unavailable",
                    "valid_frames": 0,
                    "invalid_frames": 0,
                    "duplicate_frames": 0,
                    "observation_duration_ms": 0.0,
                    "reasons": [status],
                }
                await self.service.publish(pipeline.summary())
        self.pending_publications.pop(identity, None)
        await self._subscribe_pending()

    async def _on_track_unsubscribed(self, publication, participant):
        if self._is_monitor(participant):
            return
        await self._finish_track(
            participant.identity,
            publication,
            "unsubscribed",
        )

    async def _on_track_unpublished(self, publication, participant):
        if self._is_monitor(participant):
            return
        await self._finish_track(
            participant.identity,
            publication,
            "unpublished",
        )

    async def _on_track_muted(self, publication, participant):
        if self._is_monitor(participant):
            return
        if self.active_track_sids.get(participant.identity) != publication.sid:
            return
        pipeline = self.pipelines.get(participant.identity)
        if pipeline is not None:
            await pipeline.stop_track()
            pipeline.video_track_status = "muted"
            pipeline.latest_measurements = None
            pipeline.latest_risk = None
            await self.service.publish(pipeline.summary())

    async def _on_track_unmuted(self, publication, participant):
        if self._is_monitor(participant):
            return
        track = publication.track
        if track is not None:
            await self._on_track_subscribed(track, publication, participant)

    async def _on_participant_disconnected(self, participant):
        if self._is_monitor(participant):
            return
        identity = participant.identity
        pipeline = self.pipelines.pop(identity, None)
        self.active_track_sids.pop(identity, None)
        self.requested_publications.pop(identity, None)
        self.pending_publications.pop(identity, None)
        if pipeline is not None:
            await pipeline.stop_track()
            pipeline.video_track_status = "participant_disconnected"
            pipeline.latest_measurements = None
            pipeline.latest_risk = None
            await self.service.publish(pipeline.summary())
        await self._subscribe_pending()

    async def _subscribe_pending(self):
        if len(self.requested_publications) >= MAX_MONITORED_PARTICIPANTS_PER_ROOM:
            return
        for identity, publication in list(self.pending_publications.items()):
            if self._member(identity) is None:
                self.pending_publications.pop(identity, None)
                continue
            publication.set_subscribed(True)
            livekit_media.request_high_quality(publication)
            self.requested_publications[identity] = publication.sid
            self.pending_publications.pop(identity, None)
            if len(self.requested_publications) >= MAX_MONITORED_PARTICIPANTS_PER_ROOM:
                break

    async def remove_member(self, identity):
        pipeline = self.pipelines.pop(identity, None)
        self.active_track_sids.pop(identity, None)
        self.requested_publications.pop(identity, None)
        self.pending_publications.pop(identity, None)
        if pipeline is not None:
            await pipeline.stop_track()
            pipeline.video_track_status = "participant_left_room"
            pipeline.latest_measurements = None
            pipeline.latest_risk = None
            await self.service.publish(pipeline.summary())
        await self._subscribe_pending()

    async def _on_reconnecting(self):
        for identity, pipeline in list(self.pipelines.items()):
            await pipeline.stop_track()
            pipeline.video_track_status = "reconnecting"
            pipeline.latest_measurements = None
            pipeline.latest_risk = None
            await self.service.publish(pipeline.summary())
        self.active_track_sids.clear()
        self.requested_publications.clear()

    async def _on_reconnected(self):
        for participant in list(self.room.remote_participants.values()):
            await self._on_participant_connected(participant)

    async def close(self):
        self.closing = True
        for identity, pipeline in list(self.pipelines.items()):
            await pipeline.stop_track()
            pipeline.video_track_status = "monitor_stopped"
            await self.service.publish(pipeline.summary())
        for task in list(self.tasks):
            if not task.done():
                task.cancel()
        if self.tasks:
            await asyncio.gather(*self.tasks, return_exceptions=True)
        if self.connection_attempted:
            try:
                await self.room.disconnect()
            finally:
                self.connected = False
                self.connection_attempted = False


class LiveKitMonitoringService:
    def __init__(self):
        self.monitors = {}
        self.lock = asyncio.Lock()
        livekit_media.install_native_drop_counter()
        self.deepfake_worker = DeepfakeInferenceWorker(
            on_participant_changed=self._publish_deepfake_participant,
            on_all_participants_changed=self._publish_all_deepfake_participants,
        )

    async def _publish_deepfake_participant(self, room_id, identity):
        monitor = self.monitors.get(room_id)
        pipeline = monitor.pipelines.get(identity) if monitor is not None else None
        if pipeline is not None:
            await self.publish(pipeline.summary())

    async def _publish_all_deepfake_participants(self):
        for room_id, monitor in list(self.monitors.items()):
            for identity, pipeline in list(monitor.pipelines.items()):
                await self._publish_deepfake_participant(room_id, identity)

    def worker_token(self, room_id, identity):
        return (
            livekit_api.AccessToken(
                settings.livekit_api_key,
                settings.livekit_api_secret,
            )
            .with_identity(identity)
            .with_name("DeepShield monitoring")
            .with_ttl(timedelta(seconds=3600))
            .with_grants(
                livekit_api.VideoGrants(
                    room=room_id,
                    room_join=True,
                    room_create=False,
                    can_publish=False,
                    can_subscribe=True,
                    can_publish_data=False,
                    # Invisible to other participants: the bot is not a call
                    # member and must not appear in anyone's participant list.
                    hidden=True,
                )
            )
            .to_jwt()
        )

    async def ensure_room_started(self, room_id):
        async with self.lock:
            existing = self.monitors.get(room_id)
            if existing is not None and existing.connected:
                await self.deepfake_worker.start()
                return
            monitor = RoomMonitor(self, room_id)
            self.monitors[room_id] = monitor
            try:
                await monitor.start()
                await self.deepfake_worker.start()
            except Exception as exc:
                self.monitors.pop(room_id, None)
                await monitor.close()
                logger.exception("Could not start LiveKit monitor room=%s.", room_id)
                raise LiveKitMonitoringUnavailable(
                    "server_side_media_monitor_unavailable"
                ) from exc

    async def publish(self, event):
        if not isinstance(event, dict):
            logger.warning("Dropped malformed monitoring event.")
            return
        room_id = event.get("room_id")
        if not isinstance(room_id, str) or not room_id:
            logger.warning("Dropped monitoring event without a room identity.")
            return
        monitor = self.monitors.get(room_id)
        if monitor is None:
            return
        identity = event.get("participant_identity")
        if (
            not isinstance(identity, str)
            or not identity
            or monitor._member(identity) is None
        ):
            return
        sanitized = _sanitize_summary(event, monitor.room_id, identity)
        if sanitized is None:
            logger.warning(
                "Dropped monitoring event with mismatched room or identity."
            )
            return
        if monitor.latest.get(identity) == sanitized:
            # Nothing changed (same trust dashboard, same measurements).
            return
        monitor.latest[identity] = sanitized
        await rooms.broadcast(monitor.room_id, sanitized)

    def snapshot(self, room_id):
        monitor = self.monitors.get(room_id)
        room = rooms.get_room(room_id)
        if room is None:
            return []
        if monitor is None:
            return [
                _empty_summary(
                    room_id,
                    identity,
                    member,
                    "worker_unavailable",
                    self.deepfake_worker.snapshot(room_id, identity),
                )
                for identity, member in room["members"].items()
            ]
        return [
            dict(monitor.latest[identity])
            if identity in monitor.latest
            else _empty_summary(
                room_id,
                identity,
                member,
                "waiting_for_video" if monitor.connected else "worker_unavailable",
                # The worker's real state (loading / not enough data / ...),
                # not the default "unavailable", before the first summary.
                self.deepfake_worker.snapshot(room_id, identity),
            )
            for identity, member in room["members"].items()
        ]

    async def refresh_participant(self, room_id, identity):
        """Re-publish one participant's summary now (e.g. after a liveness
        outcome changed their trust evidence)."""
        await self._publish_deepfake_participant(room_id, identity)

    async def remove_member(self, room_id, identity):
        monitor = self.monitors.get(room_id)
        if monitor is not None:
            await monitor.remove_member(identity)
        self.deepfake_worker.clear_participant(room_id, identity)

    async def stop_room(self, room_id):
        async with self.lock:
            monitor = self.monitors.pop(room_id, None)
            if monitor is not None:
                await monitor.close()
        self.deepfake_worker.clear_room(room_id)

    async def close(self):
        for room_id in list(self.monitors):
            await self.stop_room(room_id)
        await self.deepfake_worker.close()


livekit_monitoring = LiveKitMonitoringService()
