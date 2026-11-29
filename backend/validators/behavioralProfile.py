"""Build privacy-minimized, versioned profiles from successful enrollment attempts."""

import math
import os
from datetime import datetime, timezone

from validators.behavioralRisk import (
    BEHAVIORAL_RISK_MIN_COVERAGE,
    BEHAVIORAL_RISK_MIN_DEVIATING_FEATURES,
    LIVE_EXCLUDED_BEHAVIORAL_FEATURES,
    LIVE_FEATURE_DENOMINATOR,
)


BEHAVIORAL_PROFILE_VERSION = 1
BEHAVIORAL_BASELINE_VERSION = 1
# Enrollment prompts whose frames never feed baseline statistics.
BASELINE_EXCLUDED_PROMPTS = frozenset({"occlusion"})


def _read_positive_float(name, default):
    value = os.getenv(name)
    if value is None:
        return float(default)
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RuntimeError(f"{name} must be a number") from exc
    if not math.isfinite(number) or number <= 0:
        raise RuntimeError(f"{name} must be positive")
    return number


def _read_ratio(name, default):
    number = _read_positive_float(name, default)
    if number > 1:
        raise RuntimeError(f"{name} must be between 0 and 1")
    return number


try:
    BEHAVIORAL_MIN_BASELINE_SESSIONS = int(
        os.getenv("BEHAVIORAL_MIN_BASELINE_SESSIONS", "3")
    )
except (TypeError, ValueError, OverflowError) as exc:
    raise RuntimeError(
        "BEHAVIORAL_MIN_BASELINE_SESSIONS must be an integer"
    ) from exc
BEHAVIORAL_MIN_SESSION_OBSERVATION_MS = _read_positive_float(
    "BEHAVIORAL_MIN_SESSION_OBSERVATION_MS", 1000.0
)
BEHAVIORAL_MAX_INVALID_FRAME_RATIO = _read_ratio(
    "BEHAVIORAL_MAX_INVALID_FRAME_RATIO", 0.25
)
BEHAVIORAL_MAX_DUPLICATE_FRAME_RATIO = _read_ratio(
    "BEHAVIORAL_MAX_DUPLICATE_FRAME_RATIO", 0.25
)
BEHAVIORAL_MAX_CROSS_SESSION_CV = _read_ratio(
    "BEHAVIORAL_MAX_CROSS_SESSION_CV", 0.50
)
BEHAVIORAL_MAX_YAW_PITCH_STD = _read_positive_float(
    "BEHAVIORAL_MAX_YAW_PITCH_STD", 0.25
)
BEHAVIORAL_MAX_ROLL_CIRCULAR_STD_RAD = _read_positive_float(
    "BEHAVIORAL_MAX_ROLL_CIRCULAR_STD_RAD", 0.35
)
if BEHAVIORAL_MIN_BASELINE_SESSIONS < 2:
    raise RuntimeError("BEHAVIORAL_MIN_BASELINE_SESSIONS must be at least 2")


def _read_positive_int(name, default):
    value = os.getenv(name)
    if value is None:
        return int(default)
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RuntimeError(f"{name} must be an integer") from exc
    if number < 1:
        raise RuntimeError(f"{name} must be at least 1")
    return number


# Features the live path cannot measure play no part in establishment.
ESTABLISHMENT_EXCLUDED_FEATURES = frozenset(
    tuple(key.split(".", 1)) for key in LIVE_EXCLUDED_BEHAVIORAL_FEATURES
)


BEHAVIORAL_FEATURE_MIN_SESSIONS = {
    ("eye", "normalized_ear"): _read_positive_int(
        "BEHAVIORAL_MIN_EAR_SESSIONS", BEHAVIORAL_MIN_BASELINE_SESSIONS
    ),
    ("mouth", "mar"): _read_positive_int(
        "BEHAVIORAL_MIN_MAR_SESSIONS", BEHAVIORAL_MIN_BASELINE_SESSIONS
    ),
    ("blink", "duration_ms"): _read_positive_int(
        "BEHAVIORAL_MIN_BLINK_DURATION_SESSIONS", BEHAVIORAL_MIN_BASELINE_SESSIONS
    ),
    ("blink", "inter_blink_interval_ms"): _read_positive_int(
        "BEHAVIORAL_MIN_BLINK_INTERVAL_SESSIONS", BEHAVIORAL_MIN_BASELINE_SESSIONS
    ),
    ("blink", "frequency_per_minute"): _read_positive_int(
        "BEHAVIORAL_MIN_BLINK_FREQUENCY_SESSIONS", BEHAVIORAL_MIN_BASELINE_SESSIONS
    ),
    ("head_movement", "yaw_proxy"): _read_positive_int(
        "BEHAVIORAL_MIN_YAW_SESSIONS", BEHAVIORAL_MIN_BASELINE_SESSIONS
    ),
    ("head_movement", "pitch_proxy"): _read_positive_int(
        "BEHAVIORAL_MIN_PITCH_SESSIONS", BEHAVIORAL_MIN_BASELINE_SESSIONS
    ),
    ("head_movement", "roll_degrees"): _read_positive_int(
        "BEHAVIORAL_MIN_ROLL_SESSIONS", BEHAVIORAL_MIN_BASELINE_SESSIONS
    ),
}

BEHAVIORAL_FEATURE_MIN_OBSERVATIONS = {
    ("eye", "normalized_ear"): _read_positive_int(
        "BEHAVIORAL_MIN_EAR_OBSERVATIONS", 2
    ),
    ("mouth", "mar"): _read_positive_int(
        "BEHAVIORAL_MIN_MAR_OBSERVATIONS", 2
    ),
    ("blink", "duration_ms"): _read_positive_int(
        "BEHAVIORAL_MIN_BLINK_DURATION_OBSERVATIONS", 2
    ),
    ("blink", "inter_blink_interval_ms"): _read_positive_int(
        "BEHAVIORAL_MIN_BLINK_INTERVAL_OBSERVATIONS", 2
    ),
    ("blink", "frequency_per_minute"): _read_positive_int(
        "BEHAVIORAL_MIN_BLINK_FREQUENCY_OBSERVATIONS", 1
    ),
    ("head_movement", "yaw_proxy"): _read_positive_int(
        "BEHAVIORAL_MIN_YAW_OBSERVATIONS", 2
    ),
    ("head_movement", "pitch_proxy"): _read_positive_int(
        "BEHAVIORAL_MIN_PITCH_OBSERVATIONS", 2
    ),
    ("head_movement", "roll_degrees"): _read_positive_int(
        "BEHAVIORAL_MIN_ROLL_OBSERVATIONS", 2
    ),
}


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _count(value):
    try:
        count = int(value)
    except (TypeError, ValueError, OverflowError):
        return 0
    return count if count >= 0 else 0


def _summary(values):
    finite_values = [number for value in values if (number := _number(value)) is not None]
    count = len(finite_values)
    if not count:
        return {"mean": None, "standard_deviation": None, "count": 0}

    mean = sum(finite_values) / count
    standard_deviation = None
    if count > 1:
        standard_deviation = math.sqrt(
            sum((value - mean) ** 2 for value in finite_values) / count
        )
    return {
        "mean": mean,
        "standard_deviation": standard_deviation,
        "count": count,
    }


def _merge_summaries(summaries):
    groups = []
    for summary in summaries:
        count = _count(summary.get("count", 0))
        mean = _number(summary.get("mean"))
        if count and mean is not None:
            groups.append((count, mean, _number(summary.get("standard_deviation"))))

    total = sum(count for count, _mean, _std in groups)
    if not total:
        return {"mean": None, "standard_deviation": None, "count": 0}

    mean = sum(count * group_mean for count, group_mean, _std in groups) / total
    standard_deviation = None
    if total > 1 and all(count == 1 or std is not None for count, _mean, std in groups):
        squared_deviation = sum(
            count * (
                (std or 0.0) ** 2 + (group_mean - mean) ** 2
            )
            for count, group_mean, std in groups
        )
        standard_deviation = math.sqrt(squared_deviation / total)

    return {
        "mean": mean,
        "standard_deviation": standard_deviation,
        "count": total,
    }


def capture_resolution(value):
    """Return a validated {"width", "height"} dict, or None."""
    if not isinstance(value, dict):
        return None
    width, height = value.get("width"), value.get("height")
    if (
        type(width) is not int
        or type(height) is not int
        or not 0 < width <= 10000
        or not 0 < height <= 10000
    ):
        return None
    return {"width": width, "height": height}


def _valid_observations(attempt):
    return [
        observation
        for observation in attempt.get("observations", [])
        if observation.get("frame_quality_status") == "valid"
        and observation.get("quality", {}).get("valid") is True
    ]


def _blink_frequency_windows(attempt):
    windows = []
    segment = []
    segment_index = 0

    def finish_segment():
        nonlocal segment_index
        if not segment:
            return
        segment_index += 1
        measured = [
            observation
            for observation in segment
            if _number(observation.get("blink_frequency_per_minute")) is not None
        ]
        if measured:
            last = measured[-1]
            windows.append({
                "window_index": segment_index - 1,
                "per_minute": _number(last["blink_frequency_per_minute"]),
                "observation_window_ms": _number(
                    last.get("observation_window_ms")
                ),
            })
        segment.clear()

    for observation in attempt.get("observations", []):
        status = observation.get("frame_quality_status")
        if status == "duplicate":
            continue
        if status != "valid" or observation.get("quality", {}).get("valid") is not True:
            finish_segment()
            continue

        window_duration = _number(observation.get("observation_window_ms"))
        if segment and window_duration == 0:
            finish_segment()
        segment.append(observation)

    finish_segment()
    return windows


def _quality_summary(attempt):
    reasons = attempt.get("frame_quality_rejection_reasons", {})
    return {
        "total_received_frames": _count(attempt.get("total_received_frames")),
        "valid_frames": _count(attempt.get("valid_frames")),
        "invalid_frames": _count(attempt.get("invalid_frames")),
        "duplicate_frames": _count(attempt.get("duplicate_frames")),
        "observation_duration_ms": _number(
            attempt.get("observation_duration_ms")
        ) or 0.0,
        "completed_blink_cycles": _count(
            attempt.get("completed_blink_cycles")
        ),
        "frame_quality_rejection_reasons": {
            str(reason): _count(count)
            for reason, count in reasons.items()
            if _count(count)
        },
        "prompts_completed": 1,
        "successful_attempts": 1,
    }


def summarize_attempt(attempt):
    """Return only aggregates and metadata; omit extractor state and raw frames."""
    observations = _valid_observations(attempt)
    blink_events = [
        observation["blink_event"]
        for observation in observations
        if isinstance(observation.get("blink_event"), dict)
    ]
    head_poses = [
        observation.get("head_pose") or {}
        for observation in observations
    ]

    features = {
        "eye": {
            "normalized_ear": _summary(
                observation.get("ear") for observation in observations
            ),
        },
        "mouth": {
            "mar": _summary(
                observation.get("mar") for observation in observations
            ),
        },
        "blink": {
            "completed_count": len(blink_events),
            "duration_ms": _summary(
                event.get("duration_ms") for event in blink_events
            ),
            "inter_blink_interval_ms": _summary(
                event.get("inter_blink_interval_ms") for event in blink_events
            ),
            "frequency_per_minute": _blink_frequency_windows(attempt),
            "valid_observation_window_ms": _quality_summary(attempt)[
                "observation_duration_ms"
            ],
        },
        "head_movement": {
            "yaw_proxy": _summary(pose.get("yaw") for pose in head_poses),
            "pitch_proxy": _summary(pose.get("pitch") for pose in head_poses),
            "roll_degrees": _summary(
                pose.get("roll_degrees") for pose in head_poses
            ),
        },
    }
    return {
        "total_observations": len(observations),
        "features": features,
        "quality": _quality_summary(attempt),
        "capture_resolution": capture_resolution(attempt.get("capture_resolution")),
    }


def _aggregate_features(feature_sets):
    eye = [features.get("eye", {}) for features in feature_sets]
    mouth = [features.get("mouth", {}) for features in feature_sets]
    blink = [features.get("blink", {}) for features in feature_sets]
    head = [features.get("head_movement", {}) for features in feature_sets]

    return {
        "eye": {
            "normalized_ear": _merge_summaries(
                item.get("normalized_ear", {}) for item in eye
            ),
        },
        "mouth": {
            "mar": _merge_summaries(item.get("mar", {}) for item in mouth),
        },
        "blink": {
            "completed_count": sum(
                _count(item.get("completed_count")) for item in blink
            ),
            "duration_ms": _merge_summaries(
                item.get("duration_ms", {}) for item in blink
            ),
            "inter_blink_interval_ms": _merge_summaries(
                item.get("inter_blink_interval_ms", {}) for item in blink
            ),
            "frequency_per_minute": [
                dict(window)
                for item in blink
                for window in item.get("frequency_per_minute", [])
            ],
            "valid_observation_window_ms": sum(
                _number(item.get("valid_observation_window_ms")) or 0.0
                for item in blink
            ),
        },
        "head_movement": {
            key: _merge_summaries(item.get(key, {}) for item in head)
            for key in ("yaw_proxy", "pitch_proxy", "roll_degrees")
        },
    }


def _aggregate_quality(quality_sets):
    count_fields = (
        "total_received_frames",
        "valid_frames",
        "invalid_frames",
        "duplicate_frames",
        "completed_blink_cycles",
        "prompts_completed",
        "successful_attempts",
    )
    totals = {
        key: sum(_count(quality.get(key)) for quality in quality_sets)
        for key in count_fields
    }
    totals["observation_duration_ms"] = sum(
        _number(quality.get("observation_duration_ms")) or 0.0
        for quality in quality_sets
    )
    reasons = {}
    for quality in quality_sets:
        for reason, count in quality.get(
            "frame_quality_rejection_reasons", {}
        ).items():
            reasons[reason] = reasons.get(reason, 0) + _count(count)
    totals["frame_quality_rejection_reasons"] = reasons
    return totals


def _baseline_scalar_paths():
    return (
        ("eye", "normalized_ear"),
        ("mouth", "mar"),
        ("blink", "duration_ms"),
        ("blink", "inter_blink_interval_ms"),
        ("head_movement", "yaw_proxy"),
        ("head_movement", "pitch_proxy"),
        ("head_movement", "roll_degrees"),
    )


def _session_feature_values(session):
    features = session.get("features", {})
    values = {}
    for category, feature in _baseline_scalar_paths():
        if (category, feature) in ESTABLISHMENT_EXCLUDED_FEATURES:
            continue
        summary = features.get(category, {}).get(feature)
        if isinstance(summary, dict):
            mean = _number(summary.get("mean"))
            if mean is not None:
                values[(category, feature)] = mean
    if ("blink", "frequency_per_minute") in ESTABLISHMENT_EXCLUDED_FEATURES:
        return values
    blink = features.get("blink", {})
    frequencies = [
        window.get("per_minute")
        for window in blink.get("frequency_per_minute", [])
        if isinstance(window, dict)
    ]
    finite_frequencies = [
        number for value in frequencies
        if (number := _number(value)) is not None
    ]
    if finite_frequencies:
        values[("blink", "frequency_per_minute")] = (
            sum(finite_frequencies) / len(finite_frequencies)
        )
    return values


def _session_feature_observation_counts(session):
    features = session.get("features", {})
    counts = {}
    for category, feature in _baseline_scalar_paths():
        if (category, feature) in ESTABLISHMENT_EXCLUDED_FEATURES:
            continue
        summary = features.get(category, {}).get(feature)
        if isinstance(summary, dict):
            count = _count(summary.get("count"))
            if count:
                counts[(category, feature)] = count
    if ("blink", "frequency_per_minute") in ESTABLISHMENT_EXCLUDED_FEATURES:
        return counts
    blink = features.get("blink", {})
    windows = blink.get("frequency_per_minute", [])
    if isinstance(windows, list):
        finite_windows = [
            1 for window in windows
            if isinstance(window, dict)
            and _number(window.get("per_minute")) is not None
        ]
        if finite_windows:
            counts[("blink", "frequency_per_minute")] = len(finite_windows)
    return counts


def _session_is_eligible(session):
    if not isinstance(session, dict):
        return False, ["invalid_session"]
    if not session.get("session_id"):
        return False, ["missing_session_id"]

    quality = session.get("quality", {})
    if not isinstance(quality, dict):
        return False, ["missing_quality"]

    reasons = []
    total = _count(quality.get("total_received_frames"))
    valid = _count(quality.get("valid_frames"))
    invalid = _count(quality.get("invalid_frames"))
    duplicate = _count(quality.get("duplicate_frames"))

    duration = _number(quality.get("observation_duration_ms"))
    if duration is None or duration < BEHAVIORAL_MIN_SESSION_OBSERVATION_MS:
        reasons.append("insufficient_observation_duration")

    received_denominator = total
    if received_denominator <= 0:
        reasons.append("no_received_frames")
    else:
        if invalid / received_denominator > BEHAVIORAL_MAX_INVALID_FRAME_RATIO:
            reasons.append("invalid_frame_ratio_too_high")
        if duplicate / received_denominator > BEHAVIORAL_MAX_DUPLICATE_FRAME_RATIO:
            reasons.append("duplicate_frame_ratio_too_high")
    if valid <= 0:
        reasons.append("no_valid_frames")

    if not isinstance(session.get("features"), dict):
        reasons.append("missing_features")
    elif not _session_feature_values(session):
        reasons.append("no_usable_feature_values")

    return not reasons, sorted(set(reasons))


def _roll_circular_standard_deviation(values):
    if len(values) < 2:
        return None
    angles = [math.radians(value) for value in values]
    sin_mean = sum(math.sin(value) for value in angles) / len(angles)
    cos_mean = sum(math.cos(value) for value in angles) / len(angles)
    resultant = math.sqrt(sin_mean * sin_mean + cos_mean * cos_mean)
    resultant = min(1.0, max(0.0, resultant))
    if resultant <= 0:
        return math.pi
    return math.sqrt(max(0.0, -2.0 * math.log(resultant)))


def _feature_consistency(category, feature, values):
    if len(values) < BEHAVIORAL_FEATURE_MIN_SESSIONS[(category, feature)]:
        return None, f"insufficient_{category}_{feature}_sessions"

    if category == "head_movement" and feature in {"yaw_proxy", "pitch_proxy"}:
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        dispersion = math.sqrt(variance)
        consistent = dispersion <= BEHAVIORAL_MAX_YAW_PITCH_STD
        return {
            "method": "cross_session_population_standard_deviation",
            "dispersion": dispersion,
            "consistent": consistent,
            "unit": "normalized_proxy",
        }, None if consistent else f"inconsistent_{category}_{feature}"

    if category == "head_movement" and feature == "roll_degrees":
        dispersion = _roll_circular_standard_deviation(values)
        if dispersion is None:
            return None, f"insufficient_{category}_{feature}_sessions"
        consistent = dispersion <= BEHAVIORAL_MAX_ROLL_CIRCULAR_STD_RAD
        return {
            "method": "circular_standard_deviation",
            "dispersion": dispersion,
            "dispersion_radians": dispersion,
            "consistent": consistent,
            "unit": "radians",
        }, None if consistent else f"inconsistent_{category}_{feature}"

    summary = _summary(values)
    mean = summary["mean"]
    if mean is None or abs(mean) <= 1e-12:
        return {
            "method": "coefficient_of_variation",
            "coefficient_of_variation": None,
            "consistent": False,
            "unit": "ratio",
        }, f"inconsistent_or_near_zero_{category}_{feature}"

    coefficient = (summary["standard_deviation"] or 0.0) / abs(mean)
    if not math.isfinite(coefficient):
        consistent = False
    else:
        consistent = coefficient <= BEHAVIORAL_MAX_CROSS_SESSION_CV
    return {
        "method": "coefficient_of_variation",
        "coefficient_of_variation": coefficient,
        "consistent": consistent,
        "unit": "ratio",
    }, None if consistent else f"inconsistent_{category}_{feature}"


def evaluate_behavioral_baseline(profile, now=None):
    """Establish a conservative baseline only from quality-valid distinct sessions."""
    now = now or datetime.now(timezone.utc)
    previous = profile.get("baseline")
    profile_status = profile.get("status")
    if isinstance(previous, dict):
        previous_baseline_status = previous.get("status")
        if previous_baseline_status not in {"provisional", "established"}:
            raise ValueError("malformed_behavioral_baseline_status")
        if profile_status not in {None, "provisional", "established"}:
            raise ValueError("malformed_behavioral_profile_status")
        if profile_status == "established" and previous_baseline_status != "established":
            raise ValueError("behavioral_profile_status_mismatch")
        if profile_status == "provisional" and previous_baseline_status == "established":
            raise ValueError("behavioral_profile_status_mismatch")

    history = profile.get("enrollment_sessions", [])
    if not isinstance(history, list):
        history = []

    eligible = []
    excluded_reasons = {}
    seen_session_ids = set()
    for session in history:
        if not isinstance(session, dict):
            excluded_reasons["invalid_session"] = (
                excluded_reasons.get("invalid_session", 0) + 1
            )
            continue
        session_id = session.get("session_id")
        if not isinstance(session_id, str) or not session_id:
            excluded_reasons["missing_session_id"] = (
                excluded_reasons.get("missing_session_id", 0) + 1
            )
            continue
        if session_id in seen_session_ids:
            excluded_reasons["duplicate_session"] = (
                excluded_reasons.get("duplicate_session", 0) + 1
            )
            continue
        seen_session_ids.add(session_id)
        eligible_session, reasons = _session_is_eligible(session)
        if eligible_session:
            eligible.append(session)
        else:
            for reason in reasons:
                excluded_reasons[reason] = excluded_reasons.get(reason, 0) + 1

    reasons = []
    if len(eligible) < BEHAVIORAL_MIN_BASELINE_SESSIONS:
        reasons.append(
            "requires_"
            f"{BEHAVIORAL_MIN_BASELINE_SESSIONS}_eligible_sessions"
        )

    session_feature_values = [
        _session_feature_values(session) for session in eligible
    ]

    previous = profile.get("baseline")
    if isinstance(previous, dict) and previous.get("status") == "established":
        previous_features = previous.get("features", {})
        baseline_compatible = []
        for session, values in zip(eligible, session_feature_values):
            anomalous = False
            for (category, feature), value in values.items():
                reference = (
                    previous_features.get(category, {}).get(feature)
                    if isinstance(previous_features, dict)
                    else None
                )
                reference_mean = _number(reference.get("mean")) if isinstance(reference, dict) else None
                if reference_mean is not None and abs(reference_mean) > 1e-12:
                    relative_deviation = abs(value - reference_mean) / abs(reference_mean)
                    if relative_deviation > BEHAVIORAL_MAX_CROSS_SESSION_CV:
                        anomalous = True
                        break
            if anomalous:
                excluded_reasons["baseline_anomaly"] = (
                    excluded_reasons.get("baseline_anomaly", 0) + 1
                )
            else:
                baseline_compatible.append(session)
        eligible = baseline_compatible
        session_feature_values = [
            _session_feature_values(session) for session in eligible
        ]

    feature_names = set()
    for values in session_feature_values:
        feature_names.update(values)

    session_observation_counts = [
        _session_feature_observation_counts(session) for session in eligible
    ]

    baseline_features = {}
    consistency = {}
    for category, feature in sorted(feature_names):
        key = (category, feature)
        usable = [
            (value, counts.get(key, 0))
            for value, counts in zip(
                session_feature_values,
                session_observation_counts,
            )
            if key in value
        ]
        minimum_observations = BEHAVIORAL_FEATURE_MIN_OBSERVATIONS[key]
        usable = [
            (value[key], count)
            for value, count in usable
            if count >= minimum_observations
        ]
        minimum_sessions = BEHAVIORAL_FEATURE_MIN_SESSIONS[key]
        if len(usable) < minimum_sessions:
            reasons.append(f"insufficient_{category}_{feature}_sessions")
            continue

        values = [value for value, _count in usable]
        summary = _summary(values)
        metric, inconsistent_reason = _feature_consistency(
            category, feature, values
        )
        consistency[f"{category}.{feature}"] = {
            **(metric or {}),
            "session_count": len(values),
            "observation_count": sum(
                count for _value, count in usable
            ),
            "minimum_session_count": minimum_sessions,
            "minimum_observation_count": minimum_observations,
        }
        if inconsistent_reason:
            reasons.append(inconsistent_reason)
        if metric and metric.get("consistent") is True:
            baseline_features.setdefault(category, {})[feature] = summary

    # Inconsistent features are already left out of baseline_features; they no
    # longer block establishment. What matters is whether the consistent ones
    # can satisfy the live coverage gate (behavioralRisk.assess_live_behaviour)
    # over the features the live path can actually measure.
    consistent_features = sorted(
        key for key, check in consistency.items() if check.get("consistent") is True
    )
    consistent_coverage = len(consistent_features) / LIVE_FEATURE_DENOMINATOR
    coverage_met = (
        consistent_coverage >= BEHAVIORAL_RISK_MIN_COVERAGE
        and len(consistent_features) >= BEHAVIORAL_RISK_MIN_DEVIATING_FEATURES
    )
    sessions_met = len(eligible) >= BEHAVIORAL_MIN_BASELINE_SESSIONS
    established = sessions_met and coverage_met
    if sessions_met and not coverage_met:
        reasons.append(
            "insufficient_consistent_feature_coverage_"
            f"{len(consistent_features)}_of_{LIVE_FEATURE_DENOMINATOR}"
        )
    if established:
        reasons.append(
            "established_on_consistent_feature_coverage_"
            f"{len(consistent_features)}_of_{LIVE_FEATURE_DENOMINATOR}"
        )
        if len(consistent_features) < len(consistency):
            reasons.append("inconsistent_features_excluded_from_baseline")
    if not consistency:
        reasons.append("no_cross_session_consistency_measurements")
        established = False
    if not baseline_features:
        reasons.append("no_eligible_feature_baseline")
        established = False

    previous = profile.get("baseline")
    if isinstance(previous, dict) and previous.get("status") == "established":
        # Once established, all subsequent enrollment data is historical
        # context only. Bad or anomalous sessions cannot overwrite the
        # established feature snapshot.
        established = True
        baseline_features = previous.get("features", baseline_features)
        consistency = previous.get("consistency", consistency)
        reasons = [
            "existing_established_baseline_preserved",
            *reasons,
        ]

    status = "established" if established else "provisional"
    result = {
        "version": BEHAVIORAL_BASELINE_VERSION,
        "status": status,
        "established_at": now if established else None,
        "features": baseline_features,
        "consistency": consistency,
        "eligible_session_count": len(eligible),
        "consistent_features": consistent_features,
        "consistent_feature_coverage": consistent_coverage,
        "eligible_session_ids": [
            session["session_id"] for session in eligible
        ],
        "exclusion_counts": excluded_reasons,
        "establishment_reasons": reasons,
        "criteria": {
            "minimum_eligible_sessions": BEHAVIORAL_MIN_BASELINE_SESSIONS,
            "minimum_observation_ms": BEHAVIORAL_MIN_SESSION_OBSERVATION_MS,
            "maximum_invalid_frame_ratio": BEHAVIORAL_MAX_INVALID_FRAME_RATIO,
            "maximum_duplicate_frame_ratio": BEHAVIORAL_MAX_DUPLICATE_FRAME_RATIO,
            "maximum_cross_session_cv": BEHAVIORAL_MAX_CROSS_SESSION_CV,
            "minimum_live_feature_coverage": BEHAVIORAL_RISK_MIN_COVERAGE,
            "minimum_consistent_features": BEHAVIORAL_RISK_MIN_DEVIATING_FEATURES,
            "live_feature_denominator": LIVE_FEATURE_DENOMINATOR,
            "excluded_features": sorted(LIVE_EXCLUDED_BEHAVIORAL_FEATURES),
            "scientifically_validated": False,
        },
    }
    if isinstance(previous, dict) and previous.get("established_at") is not None:
        result["established_at"] = previous["established_at"]
    return result


def _successful_session_summary(session, session_id, created_at):
    prompt_results = session.get("prompt_results_by_index", [])
    attempts = session.get("behavioral_attempts", {})
    prompt_summaries = []
    attempt_summaries = []
    excluded_prompts = []
    session_resolution = None

    if len(prompt_results) != len(session.get("prompts", [])):
        raise ValueError("behavioral_prompt_results_incomplete")

    for prompt_index, prompt_id in enumerate(session["prompts"]):
        result = prompt_results[prompt_index]
        if not result or not result.get("ok"):
            raise ValueError("behavioral_enrollment_not_successful")
        attempt_number = result.get("attempt_number")
        if type(attempt_number) is not int or attempt_number < 1:
            raise ValueError("behavioral_success_attempt_missing")

        attempt = attempts.get((prompt_index, attempt_number))
        if (
            attempt is None
            or not attempt.get("closed")
            or attempt.get("prompt_id") != prompt_id
        ):
            raise ValueError("behavioral_success_attempt_incomplete")

        if prompt_id in BASELINE_EXCLUDED_PROMPTS:
            # The step had to pass, but a hand over the face is not normal
            # facial behavior: none of its frames feed the baseline.
            excluded_prompts.append({
                "prompt_index": prompt_index,
                "prompt_id": prompt_id,
                "successful_attempt_number": attempt_number,
            })
            continue

        summary = summarize_attempt(attempt)
        session_resolution = session_resolution or summary["capture_resolution"]
        feature_data = summary["features"]
        for window in feature_data["blink"]["frequency_per_minute"]:
            window.update({
                "session_id": session_id,
                "prompt_index": prompt_index,
                "attempt_number": attempt_number,
            })

        prompt_summaries.append({
            "prompt_index": prompt_index,
            "prompt_id": prompt_id,
            "status": "passed",
            "successful_attempt_number": attempt_number,
            "features": feature_data,
            "quality": summary["quality"],
        })
        attempt_summaries.append({
            "prompt_index": prompt_index,
            "prompt_id": prompt_id,
            "attempt_number": attempt_number,
            "status": "passed",
            "total_observations": summary["total_observations"],
            "features": feature_data,
            "quality": summary["quality"],
        })

    features = _aggregate_features(
        [attempt["features"] for attempt in attempt_summaries]
    )
    quality = _aggregate_quality(
        [attempt["quality"] for attempt in attempt_summaries]
    )
    result = {
        "session_id": session_id,
        "created_at": created_at,
        "total_observations": sum(
            attempt["total_observations"] for attempt in attempt_summaries
        ),
        "features": features,
        "quality": quality,
        "prompt_summaries": prompt_summaries,
        "attempt_summaries": attempt_summaries,
    }
    if excluded_prompts:
        result["baseline_excluded_prompts"] = excluded_prompts
    if session_resolution is not None:
        result["capture_resolution"] = session_resolution
    return result


def build_behavioral_profile(
    session,
    session_id,
    previous_profile=None,
    created_at=None,
):
    """Append one fully successful enrollment and recompute cumulative summaries."""
    now = created_at or datetime.now(timezone.utc)
    current_session = _successful_session_summary(session, session_id, now)

    if previous_profile is None:
        history = []
        profile_created_at = now
    else:
        if (
            not isinstance(previous_profile, dict)
            or previous_profile.get("version") != BEHAVIORAL_PROFILE_VERSION
            or not isinstance(previous_profile.get("enrollment_sessions"), list)
            or previous_profile.get("sessions_count")
            != len(previous_profile["enrollment_sessions"])
            or any(
                not isinstance(item, dict)
                or not isinstance(item.get("features"), dict)
                or not isinstance(item.get("quality"), dict)
                or not isinstance(item.get("total_observations"), int)
                for item in previous_profile.get("enrollment_sessions", [])
            )
        ):
            raise ValueError("unsupported_or_inconsistent_behavioral_profile")
        history = list(previous_profile["enrollment_sessions"])
        if any(
            item.get("session_id") == session_id
            for item in history if isinstance(item, dict)
        ):
            raise ValueError("behavioral_enrollment_session_already_stored")
        profile_created_at = previous_profile.get("created_at") or now

    history.append(current_session)
    profile = {
        "version": BEHAVIORAL_PROFILE_VERSION,
        "status": "provisional",
        "created_at": profile_created_at,
        "updated_at": now,
        "sessions_count": len(history),
        "total_observations": sum(
            _count(item.get("total_observations")) for item in history
        ),
        "features": _aggregate_features(
            [item.get("features", {}) for item in history]
        ),
        "quality": _aggregate_quality(
            [item.get("quality", {}) for item in history]
        ),
        "enrollment_sessions": history,
    }
    # The live path rescales landmarks to this aspect (latest session wins).
    resolution = capture_resolution(current_session.get("capture_resolution")) or (
        capture_resolution(previous_profile.get("capture_resolution"))
        if isinstance(previous_profile, dict)
        else None
    )
    if resolution is not None:
        profile["capture_resolution"] = resolution
    if previous_profile is not None and isinstance(
        previous_profile.get("baseline"), dict
    ):
        profile["baseline"] = previous_profile["baseline"]
        if previous_profile["baseline"].get("status") == "established":
            profile["status"] = "established"
    profile["baseline"] = evaluate_behavioral_baseline(profile, now=now)
    if profile["baseline"]["status"] == "established":
        profile["status"] = "established"
    return profile
