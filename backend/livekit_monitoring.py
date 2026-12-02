"""Server-side LiveKit video ingestion and participant-scoped monitoring."""

import asyncio
from datetime import datetime, timedelta, timezone
import hashlib
import logging
import math
import os
import time

import cv2
import numpy as np
from livekit import api as livekit_api
from livekit import rtc

import appearance
import cv_engine
import ml_signals
import rooms
import sessions
import verification_fusion
import verification_log
from api.face_utils import FaceEncodingError, validate_face_encoding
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

logger = logging.getLogger("deepshield.livekit_monitoring")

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


def _recheck_seconds():
    raw = os.getenv("DEEPSHIELD_FACE_RECHECK_SECONDS", "10")
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("DEEPSHIELD_FACE_RECHECK_SECONDS must be a number") from exc
    if not math.isfinite(value) or value < 0:
        raise RuntimeError("DEEPSHIELD_FACE_RECHECK_SECONDS must be >= 0")
    return value


# In-call face re-check: every this many seconds per participant, one
# quality-approved frontal frame the monitor already decoded is encoded by
# the existing dlib worker process and compared with the enrolled template;
# the latest distance replaces the join distance. 0 disables it (the join
# distance is then kept for the whole call). Default, not a calibrated value.
FACE_RECHECK_SECONDS = _recheck_seconds()
# Appearance checks (appearance/): only while one is enabled (a registered
# check with a weight above 0), one decoded single-face frame every this many
# seconds is added to a short buffer and the checks are scored on it.
APPEARANCE_SAMPLE_SECONDS = 2.0
APPEARANCE_LIVE_FRAMES = 5
# Known-box dlib encoder (patchable in tests). One re-check at a time across
# the whole server: the encoder process is shared with join verification
# and enrollment, so a busy encoder skips the re-check instead of queueing.
FACE_ENCODER = ml_signals.compute_encoding_at
_face_recheck_in_flight = False
# The Trust Dashboard entry is recomputed at most this often per participant
# (a badge change is sent at once), and broadcast only when it changed.
TRUST_DASHBOARD_MIN_INTERVAL_SECONDS = 1.0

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
    rgb = np.frombuffer(frame.data, dtype=np.uint8).reshape(
        (frame.height, frame.width, 3)
    )
    if frame.width > MAX_ANALYSIS_WIDTH:
        resized_height = max(
            1, round(frame.height * MAX_ANALYSIS_WIDTH / frame.width)
        )
        rgb = cv2.resize(
            rgb,
            (MAX_ANALYSIS_WIDTH, resized_height),
            interpolation=cv2.INTER_AREA,
        )
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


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
):
    """Analyze behavior and optionally return internal single-face crop inputs.

    include_face_input returns the decoded frame and its landmarks as
    face_frame_bgr / face_landmarks (server-internal, for the face re-check).
    """
    frame = _frame_to_bgr(video_frame)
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
            "face_frame_bgr": None,
            "face_landmarks": None,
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
        baseline = _baseline_for_risk(baseline_load)
        if baseline is not None:
            risk = assess_live_behaviour(
                baseline,
                snapshot["live_features"],
                _windowed_quality(snapshot["quality"]),
                excluded_features=LIVE_EXCLUDED_BEHAVIORAL_FEATURES,
            )
        if include_deepfake_input:
            deepfake_frame_bgr = frame
            deepfake_landmarks = usable_landmarks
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
        "face_frame_bgr": face_frame_bgr,
        "face_landmarks": face_landmarks,
    }


def _face_recheck_sample(frame, landmarks, enrolled_encoding):
    """(distance or None, status, detail) for one in-call face re-check
    frame. status: "measured", "no_frame", "not_frontal", "no_box",
    "encoding_failed" or "invalid_distance"; detail has the frame and
    face-box size (pixels) and the yaw/pitch proxies, for FACE_RECHECK.
    Runs off the event loop; the encoder runs in the dlib worker process."""
    detail = {"frame": None, "box": None, "yaw": None, "pitch": None}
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
        encoding = validate_face_encoding(FACE_ENCODER(frame, box))
    except FaceEncodingError:
        return None, "encoding_failed", detail
    distance = _finite(sessions.l2_distance(enrolled_encoding, encoding))
    if distance is None or distance < 0:
        return None, "invalid_distance", detail
    return distance, "measured", detail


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
        self.last_face_check_monotonic = None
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
        badge = verification_fusion.badge_for(fused)
        previous = self.last_dashboard
        if (
            previous is not None
            and previous["badge"] == badge
            and now - self.last_dashboard_monotonic
            < TRUST_DASHBOARD_MIN_INTERVAL_SECONDS
        ):
            return previous
        self.last_dashboard_monotonic = now
        dashboard = verification_fusion.public_dashboard(fused, badge)
        if previous is not None and {
            **dashboard, "updated_at": previous["updated_at"]
        } == previous:
            return previous
        dashboard["updated_at"] = datetime.now(timezone.utc).isoformat()
        self.last_dashboard = dashboard
        return dashboard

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
        evidence = (self.member or {}).get("trust_evidence")
        return (
            FACE_RECHECK_SECONDS > 0
            and not _face_recheck_in_flight
            and self.enrolled_encoding is not None
            and isinstance(evidence, dict)
            and evidence.get("face_threshold") is not None
            and (
                self.last_face_check_monotonic is None
                or now - self.last_face_check_monotonic >= FACE_RECHECK_SECONDS
            )
        )

    async def recheck_face(self, frame, landmarks):
        """Refresh trust_evidence.face_distance from one live frame."""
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
        # One line per sample, measured or not: distance, threshold, the
        # dashboard's face-match score, frame / face size and pose.
        threshold = evidence.get("face_threshold")
        score = verification_fusion.face_match_score(distance, threshold)
        logger.info(
            "FACE_RECHECK room=%s participant=%s status=%s distance=%s "
            "threshold=%s face_match_score=%s frame=%s face_box=%s yaw=%s pitch=%s",
            self.room_id, self.identity, status, _log_value(distance),
            _log_value(threshold, 2), _log_value(score, 2),
            _log_size(detail["frame"]), _log_size(detail["box"]),
            _log_value(detail["yaw"], 3), _log_value(detail["pitch"], 3),
        )
        if distance is None:
            return
        evidence["face_distance"] = distance
        evidence["face_source"] = "recheck"
        evidence["face_checked_at"] = time.time()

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

    def _fuse(self, now, check_expired=False):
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
            deviation = _finite(self.last_assessed_risk.get("risk"))
            if deviation is not None and 0.0 <= deviation <= 1.0:
                behavioral = 1.0 - deviation
        deviation_reason, _details = self.deviation_reason()
        window_elapsed = (
            None
            if self.track_started_monotonic is None
            else now - self.track_started_monotonic
        )
        identity_status = (self.member or {}).get("identity_verification_status")
        evidence_signals, overrides = verification_fusion.evidence_inputs(
            (self.member or {}).get("trust_evidence")
        )
        fused = verification_fusion.fuse_verification(
            identity_status,
            {
                "face_match": evidence_signals["face_match"],
                "behavioral": behavioral,
                "genconvit": self.room_monitor.service.deepfake_worker.advisory_consistency(
                    self.room_id, self.identity
                ),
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
        stream = rtc.VideoStream(
            track,
            capacity=1,
            format=rtc.VideoBufferType.RGB24,
        )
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
                    if now - self.last_publish_monotonic >= 1.0:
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
                        face_due = self.face_recheck_due(now)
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
                            face_due or appearance_due,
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
                        if (
                            face_due
                            and result.get("valid")
                            and result.get("face_frame_bgr") is not None
                        ):
                            self.last_face_check_monotonic = now
                            self.room_monitor.spawn(
                                self.recheck_face(
                                    result["face_frame_bgr"],
                                    result["face_landmarks"],
                                )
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
                    if now - self.last_publish_monotonic >= 1.0:
                        self.last_publish_monotonic = now
                        await self.room_monitor.service.publish(self.summary())
                    continue

                self.last_frame_hash = frame_hash
                self.video_track_status = "subscribed"
                self.latest_frame_at = datetime.now(timezone.utc).isoformat()
                if deepfake_due:
                    deepfake_frame = result.get("deepfake_frame_bgr")
                    deepfake_landmarks = result.get("deepfake_landmarks")
                    if (
                        result.get("valid")
                        and deepfake_frame is not None
                        and deepfake_landmarks is not None
                    ):
                        self.room_monitor.service.deepfake_worker.submit_face_landmarks(
                            self.room_id,
                            self.identity,
                            track.sid,
                            frame_id,
                            deepfake_frame,
                            deepfake_landmarks,
                        )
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

                if now - self.last_publish_monotonic >= 1.0:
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
            options=rtc.RoomOptions(auto_subscribe=False),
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
        self.requested_publications[participant.identity] = publication.sid

    async def _on_track_subscribed(self, track, publication, participant):
        if self._is_monitor(participant) or track.kind != rtc.TrackKind.KIND_VIDEO:
            return
        if publication.source != rtc.TrackSource.SOURCE_CAMERA:
            return
        pipeline = await self._ensure_pipeline(participant.identity)
        if pipeline is None:
            return
        self.requested_publications[participant.identity] = publication.sid
        self.active_track_sids[participant.identity] = track.sid
        self.pending_publications.pop(participant.identity, None)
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
