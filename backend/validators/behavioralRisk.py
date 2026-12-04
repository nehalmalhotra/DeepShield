"""Standalone live behavioural risk assessment.

This module only compares derived behavioural measurements with an established
profile. It does not make enrollment, access, or face/liveness decisions.
All thresholds are conservative engineering defaults, not scientifically
validated cutoffs.
"""

import math
import os


BEHAVIORAL_PROFILE_VERSION = 1
BEHAVIORAL_BASELINE_VERSION = 1


def _read_float(name, default, positive=False):
    value = os.getenv(name)
    if value is None:
        return float(default)
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RuntimeError(f"{name} must be a number") from exc
    if not math.isfinite(number) or (positive and number <= 0):
        raise RuntimeError(f"{name} must be a finite positive number")
    return number


BEHAVIORAL_RISK_MIN_OBSERVATION_MS = _read_float(
    "BEHAVIORAL_RISK_MIN_OBSERVATION_MS", 1000.0, positive=True
)
BEHAVIORAL_RISK_MIN_VALID_FRAMES = int(
    os.getenv("BEHAVIORAL_RISK_MIN_VALID_FRAMES", "5")
)
BEHAVIORAL_RISK_MAX_INVALID_RATIO = _read_float(
    "BEHAVIORAL_RISK_MAX_INVALID_RATIO", 0.25
)
BEHAVIORAL_RISK_MAX_DUPLICATE_RATIO = _read_float(
    "BEHAVIORAL_RISK_MAX_DUPLICATE_RATIO", 0.25
)
BEHAVIORAL_RISK_MIN_COVERAGE = _read_float(
    "BEHAVIORAL_RISK_MIN_COVERAGE", 0.60
)
BEHAVIORAL_RISK_ELEVATED_THRESHOLD = _read_float(
    "BEHAVIORAL_RISK_ELEVATED_THRESHOLD", 0.65
)
BEHAVIORAL_RISK_MIN_DEVIATING_FEATURES = int(
    os.getenv("BEHAVIORAL_RISK_MIN_DEVIATING_FEATURES", "2")
)
BEHAVIORAL_POSITIVE_RELATIVE_DEVIATION = _read_float(
    "BEHAVIORAL_POSITIVE_RELATIVE_DEVIATION", 0.25
)
BEHAVIORAL_YAW_PITCH_Z_THRESHOLD = _read_float(
    "BEHAVIORAL_YAW_PITCH_Z_THRESHOLD", 2.5
)
BEHAVIORAL_YAW_PITCH_FLOOR_STD = _read_float(
    "BEHAVIORAL_YAW_PITCH_FLOOR_STD", 0.05
)
BEHAVIORAL_ROLL_ANGLE_THRESHOLD_DEGREES = _read_float(
    "BEHAVIORAL_ROLL_ANGLE_THRESHOLD_DEGREES", 15.0
)

if (
    BEHAVIORAL_RISK_MIN_VALID_FRAMES < 1
    or BEHAVIORAL_RISK_MIN_DEVIATING_FEATURES < 2
    or not 0 <= BEHAVIORAL_RISK_MAX_INVALID_RATIO <= 1
    or not 0 <= BEHAVIORAL_RISK_MAX_DUPLICATE_RATIO <= 1
    or not 0 <= BEHAVIORAL_RISK_MIN_COVERAGE <= 1
):
    raise RuntimeError("invalid_behavioural_risk_configuration")


def _finite_number(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _finite_list(values):
    if not isinstance(values, (list, tuple)):
        return []
    return [
        number
        for value in values
        if (number := _finite_number(value)) is not None
    ]


def _mean(values):
    values = _finite_list(values)
    if not values:
        return None
    return sum(values) / len(values)


def _standard_deviation(values):
    values = _finite_list(values)
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))


def _insufficient(reason_codes, quality=None):
    return {
        "status": "insufficient",
        "risk": None,
        "coverage": 0.0,
        "usable_features": [],
        "missing_features": [],
        "feature_details": {},
        "quality": quality or {},
        "reason_codes": list(dict.fromkeys(reason_codes)),
    }


def _validate_profile(baseline):
    if not isinstance(baseline, dict):
        return ["malformed_baseline"]
    if baseline.get("version") != BEHAVIORAL_PROFILE_VERSION:
        return ["invalid_profile_version"]
    nested = baseline.get("baseline")
    if isinstance(nested, dict) and (
        baseline.get("status") in {"provisional", "established"}
        and nested.get("status") in {"provisional", "established"}
        and baseline.get("status") != nested.get("status")
    ):
        return ["profile_baseline_status_mismatch"]
    if baseline.get("status") != "established":
        return ["provisional_or_missing_profile"]

    if not isinstance(nested, dict):
        return ["missing_nested_baseline"]
    if nested.get("version") != BEHAVIORAL_BASELINE_VERSION:
        return ["invalid_baseline_version"]
    if nested.get("status") != "established":
        return ["baseline_not_established"]
    if not isinstance(nested.get("features"), dict):
        return ["malformed_baseline_features"]
    if not isinstance(nested.get("consistency"), dict):
        return ["malformed_baseline_consistency"]
    if baseline.get("status") != nested.get("status"):
        return ["profile_baseline_status_mismatch"]
    return []


def _quality_metadata(quality):
    if not isinstance(quality, dict):
        quality = {}
    return {
        key: quality.get(key)
        for key in (
            "total_received_frames",
            "valid_frames",
            "invalid_frames",
            "duplicate_frames",
            "observation_duration_ms",
            "valid_observation_window_ms",
            "completed_blink_cycles",
            "frame_quality_rejection_reasons",
        )
    }


def _positive_scalar_comparison(baseline_summary, live_values, name):
    if not isinstance(baseline_summary, dict):
        return None, "missing_baseline_summary"
    baseline_mean = _finite_number(baseline_summary.get("mean"))
    baseline_count = baseline_summary.get("count")
    if (
        baseline_mean is None
        or baseline_mean <= 1e-12
        or type(baseline_count) is not int
        or baseline_count < 1
    ):
        return None, f"invalid_baseline_{name}"

    live_values = _finite_list(live_values)
    if len(live_values) < 2:
        return None, f"insufficient_{name}_samples"
    live_mean = _mean(live_values)
    baseline_std = _finite_number(baseline_summary.get("standard_deviation"))
    if baseline_std is not None and baseline_std >= 0:
        denominator = max(
            abs(baseline_mean) * BEHAVIORAL_POSITIVE_RELATIVE_DEVIATION,
            baseline_std,
        )
    else:
        denominator = abs(baseline_mean) * BEHAVIORAL_POSITIVE_RELATIVE_DEVIATION
    relative_difference = abs(live_mean - baseline_mean) / max(
        denominator,
        1e-12,
    )
    return {
        "method": "positive_scalar_relative_deviation",
        "live_mean": live_mean,
        "baseline_mean": baseline_mean,
        "baseline_standard_deviation": baseline_std,
        "deviation": min(1.0, relative_difference),
    }, None


def _signed_difference_comparison(baseline_summary, live_values, name):
    if not isinstance(baseline_summary, dict):
        return None, "missing_baseline_summary"
    baseline_mean = _finite_number(baseline_summary.get("mean"))
    if baseline_mean is None:
        return None, f"invalid_baseline_{name}"
    live_values = _finite_list(live_values)
    if len(live_values) < 2:
        return None, f"insufficient_{name}_samples"

    live_mean = _mean(live_values)
    baseline_std = _finite_number(baseline_summary.get("standard_deviation"))
    scale = max(
        BEHAVIORAL_YAW_PITCH_FLOOR_STD,
        abs(baseline_std) if baseline_std is not None else 0.0,
    )
    z_score = abs(live_mean - baseline_mean) / scale
    normalized = z_score / BEHAVIORAL_YAW_PITCH_Z_THRESHOLD
    return {
        "method": "signed_population_difference",
        "live_mean": live_mean,
        "baseline_mean": baseline_mean,
        "baseline_standard_deviation": baseline_std,
        "z_score": z_score,
        "deviation": min(1.0, normalized),
    }, None


def _circular_distance_degrees(first, second):
    difference = (float(second) - float(first) + 180.0) % 360.0 - 180.0
    return abs(difference)


def _roll_comparison(baseline_summary, live_values):
    if not isinstance(baseline_summary, dict):
        return None, "missing_baseline_summary"
    baseline_mean = _finite_number(baseline_summary.get("mean"))
    if baseline_mean is None:
        return None, "invalid_baseline_roll"
    live_values = _finite_list(live_values)
    if len(live_values) < 2:
        return None, "insufficient_roll_samples"
    live_mean = _mean(live_values)
    distance = _circular_distance_degrees(baseline_mean, live_mean)
    normalized = distance / BEHAVIORAL_ROLL_ANGLE_THRESHOLD_DEGREES
    return {
        "method": "circular_angular_distance",
        "live_mean_degrees": live_mean,
        "baseline_mean_degrees": baseline_mean,
        "angular_distance_degrees": distance,
        "deviation": min(1.0, normalized),
    }, None


def _blink_comparison(baseline_summary, live_values, live_completed_count, name):
    if type(live_completed_count) is not int or live_completed_count < 2:
        return None, f"insufficient_{name}_events"
    return _positive_scalar_comparison(baseline_summary, live_values, name)


SUPPORTED_LIVE_FEATURES = (
    "eye.normalized_ear",
    "mouth.mar",
    "head_movement.yaw_proxy",
    "head_movement.pitch_proxy",
    "head_movement.roll_degrees",
    "blink.duration_ms",
    "blink.inter_blink_interval_ms",
    "blink.frequency_per_minute",
)

# Blinks cannot be measured on the live (LiveKit) path: frames are analysed
# every 0.2 s while the eyes-closed part of a blink lasts roughly 50-100 ms,
# so most blinks are never sampled. These features are excluded from live
# deviation and, because they can never be compared, from baseline
# establishment.
LIVE_EXCLUDED_BEHAVIORAL_FEATURES = (
    "blink.frequency_per_minute",
    "blink.duration_ms",
    "blink.inter_blink_interval_ms",
)
# Coverage denominator the live gate actually uses.
LIVE_FEATURE_DENOMINATOR = len(SUPPORTED_LIVE_FEATURES) - len(
    LIVE_EXCLUDED_BEHAVIORAL_FEATURES
)


def assess_live_behaviour(
    baseline, live_features, quality, excluded_features=None, tolerance=1.0
):
    """Purely assess derived live features against an established baseline.

    ``excluded_features`` names features (from SUPPORTED_LIVE_FEATURES) the
    caller cannot measure reliably; they are neither compared nor counted in
    the coverage denominator, so they cannot lower coverage or add deviation.

    ``tolerance`` (>= 1) divides every per-feature deviation: the caller
    widens it when landmarks are noisier than at enrollment (a small face,
    dim light). Each usable feature keeps its undivided "raw_deviation".
    """
    tolerance = _finite_number(tolerance)
    tolerance = 1.0 if tolerance is None or tolerance < 1.0 else tolerance
    excluded = frozenset(excluded_features or ()) & frozenset(SUPPORTED_LIVE_FEATURES)
    profile_errors = _validate_profile(baseline)
    quality_meta = _quality_metadata(quality)
    if profile_errors:
        return _insufficient(profile_errors, quality_meta)
    if not isinstance(live_features, dict):
        return _insufficient(["malformed_live_features"], quality_meta)

    total = _finite_number(quality_meta.get("total_received_frames"))
    valid = _finite_number(quality_meta.get("valid_frames"))
    invalid = _finite_number(quality_meta.get("invalid_frames"))
    duplicate = _finite_number(quality_meta.get("duplicate_frames"))
    duration = _finite_number(quality_meta.get("observation_duration_ms"))

    if (
        duration is None
        or duration < BEHAVIORAL_RISK_MIN_OBSERVATION_MS
    ):
        return _insufficient(["insufficient_observation_duration"], quality_meta)
    if valid is None or valid < BEHAVIORAL_RISK_MIN_VALID_FRAMES:
        return _insufficient(["insufficient_valid_frames"], quality_meta)
    if total is not None and total > 0:
        invalid_ratio = (invalid or 0.0) / total
        duplicate_ratio = (duplicate or 0.0) / total
        if invalid_ratio > BEHAVIORAL_RISK_MAX_INVALID_RATIO:
            return _insufficient(["poor_quality_invalid_frames"], quality_meta)
        if duplicate_ratio > BEHAVIORAL_RISK_MAX_DUPLICATE_RATIO:
            return _insufficient(["poor_quality_duplicate_frames"], quality_meta)
    if total is not None and total > 0 and valid is not None:
        if valid / total < (1.0 - BEHAVIORAL_RISK_MAX_INVALID_RATIO
                           - BEHAVIORAL_RISK_MAX_DUPLICATE_RATIO):
            return _insufficient(["poor_quality_valid_ratio"], quality_meta)

    nested = baseline["baseline"]
    features = nested["features"]
    consistency = nested["consistency"]
    details = {}
    usable_features = []
    missing_features = []

    comparisons = [
        ("eye.normalized_ear",
         features.get("eye", {}).get("normalized_ear"),
         live_features.get("ear"),
         "positive",
         "ear"),
        ("mouth.mar",
         features.get("mouth", {}).get("mar"),
         live_features.get("mar"),
         "positive",
         "mar"),
        ("head_movement.yaw_proxy",
         features.get("head_movement", {}).get("yaw_proxy"),
         live_features.get("yaw"),
         "signed",
         "yaw"),
        ("head_movement.pitch_proxy",
         features.get("head_movement", {}).get("pitch_proxy"),
         live_features.get("pitch"),
         "signed",
         "pitch"),
        ("head_movement.roll_degrees",
         features.get("head_movement", {}).get("roll_degrees"),
         live_features.get("roll"),
         "roll",
         "roll"),
    ]

    blink = live_features.get("blink")
    if not isinstance(blink, dict):
        blink = {}
    blink_completed = blink.get("completed_blink_count")
    blink_features = features.get("blink", {})
    comparisons.extend([
        ("blink.duration_ms",
         blink_features.get("duration_ms"),
         blink.get("duration_ms"),
         "blink_duration",
         "blink_duration"),
        ("blink.inter_blink_interval_ms",
         blink_features.get("inter_blink_interval_ms"),
         blink.get("inter_blink_interval_ms"),
         "blink_interval",
         "blink_interval"),
    ])

    for key, baseline_summary, live_values, method, name in comparisons:
        if key in excluded:
            continue
        if baseline_summary is None:
            missing_features.append(key)
            continue
        if method == "signed":
            detail, reason = _signed_difference_comparison(
                baseline_summary, live_values, name
            )
        elif method == "roll":
            detail, reason = _roll_comparison(
                baseline_summary, live_values
            )
        elif method in {"blink_duration", "blink_interval"}:
            detail, reason = _blink_comparison(
                baseline_summary,
                live_values,
                blink_completed,
                name,
            )
        else:
            detail, reason = _positive_scalar_comparison(
                baseline_summary, live_values, name
            )
        if reason:
            missing_features.append(key)
            details[key] = {"usable": False, "reason": reason}
        else:
            usable_features.append(key)
            details[key] = {"usable": True, **detail}

    frequency_live = blink.get("frequency_per_minute")
    if not isinstance(frequency_live, (list, tuple)):
        frequency_live = []
    parsed_frequency_live = []
    for value in frequency_live:
        parsed_value = _finite_number(value)
        if parsed_value is not None:
            parsed_frequency_live.append(parsed_value)
    frequency_live = parsed_frequency_live
    frequency_baseline = blink_features.get("frequency_per_minute")
    if isinstance(frequency_baseline, list):
        frequency_baseline_values = [
            _finite_number(window.get("per_minute"))
            for window in frequency_baseline
            if isinstance(window, dict)
        ]
        frequency_baseline_values = [
            value for value in frequency_baseline_values if value is not None
        ]
    else:
        frequency_baseline_values = []

    if "blink.frequency_per_minute" in excluded:
        pass
    elif frequency_baseline_values:
        if len(frequency_live) < 2:
            missing_features.append("blink.frequency_per_minute")
            details["blink.frequency_per_minute"] = {
                "usable": False,
                "reason": "insufficient_frequency_windows",
            }
        else:
            baseline_mean = _mean(frequency_baseline_values)
            live_mean = _mean(frequency_live)
            baseline_std = _standard_deviation(frequency_baseline_values)
            scale = max(
                abs(baseline_mean) * BEHAVIORAL_POSITIVE_RELATIVE_DEVIATION,
                abs(baseline_std or 0.0),
                1e-6,
            )
            deviation = min(
                1.0,
                abs(live_mean - baseline_mean) / scale,
            )
            usable_features.append("blink.frequency_per_minute")
            details["blink.frequency_per_minute"] = {
                "usable": True,
                "method": "positive_frequency_relative_deviation",
                "live_mean": live_mean,
                "baseline_mean": baseline_mean,
                "baseline_standard_deviation": baseline_std,
                "live_window_count": len(frequency_live),
                "deviation": deviation,
            }
    else:
        missing_features.append("blink.frequency_per_minute")

    reasons = []
    # The eight documented behavioural feature types supported by this
    # module, minus any the caller excluded. Feature-specific absence is
    # reported separately.
    baseline_feature_count = len(SUPPORTED_LIVE_FEATURES) - len(excluded)
    coverage = (
        len(usable_features) / baseline_feature_count
        if baseline_feature_count > 0
        else 0.0
    )
    coverage = min(1.0, coverage)
    if coverage < BEHAVIORAL_RISK_MIN_COVERAGE:
        reasons.append("insufficient_feature_coverage")
        result = _insufficient(reasons, quality_meta)
        result["coverage"] = coverage
        result["usable_features"] = usable_features
        result["missing_features"] = sorted(set(missing_features))
        result["feature_details"] = details
        return result
    if len(usable_features) < BEHAVIORAL_RISK_MIN_DEVIATING_FEATURES:
        reasons.append("insufficient_usable_features")
        result = _insufficient(reasons, quality_meta)
        result["coverage"] = coverage
        result["usable_features"] = usable_features
        result["missing_features"] = sorted(set(missing_features))
        result["feature_details"] = details
        return result

    for detail in details.values():
        if detail.get("usable") and isinstance(detail.get("deviation"), (int, float)):
            detail["raw_deviation"] = detail["deviation"]
            detail["deviation"] = min(1.0, detail["deviation"] / tolerance)

    deviations = [
        detail["deviation"]
        for detail in details.values()
        if detail.get("usable") and isinstance(detail.get("deviation"), (int, float))
    ]
    deviating = [
        deviation
        for deviation in deviations
        if deviation >= BEHAVIORAL_RISK_ELEVATED_THRESHOLD
    ]
    mean_deviation = sum(deviations) / len(deviations) if deviations else 0.0
    if len(deviating) >= BEHAVIORAL_RISK_MIN_DEVIATING_FEATURES:
        status = "elevated_risk"
    else:
        status = "low_risk"

    risk = min(1.0, max(0.0, mean_deviation))
    if status == "elevated_risk":
        risk = max(risk, BEHAVIORAL_RISK_ELEVATED_THRESHOLD)
    return {
        "status": status,
        "risk": risk,
        "coverage": coverage,
        "usable_features": usable_features,
        "missing_features": sorted(set(missing_features)),
        "feature_details": details,
        "quality": quality_meta,
        "reason_codes": reasons,
        "tolerance": tolerance,
    }
