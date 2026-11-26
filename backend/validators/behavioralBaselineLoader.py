"""Read-only loading and validation of an established behavioural baseline."""

import copy
import math

from validators.behavioralProfile import (
    BEHAVIORAL_PROFILE_VERSION,
    BEHAVIORAL_BASELINE_VERSION,
)


SUPPORTED_FEATURES = {
    ("eye", "normalized_ear"): "coefficient_of_variation",
    ("mouth", "mar"): "coefficient_of_variation",
    ("blink", "duration_ms"): "coefficient_of_variation",
    ("blink", "inter_blink_interval_ms"): "coefficient_of_variation",
    ("blink", "frequency_per_minute"): "coefficient_of_variation",
    ("head_movement", "yaw_proxy"): "cross_session_population_standard_deviation",
    ("head_movement", "pitch_proxy"): "cross_session_population_standard_deviation",
    ("head_movement", "roll_degrees"): "circular_standard_deviation",
}


def _finite_number(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _unavailable(reason_codes):
    return {
        "status": "unavailable",
        "snapshot": None,
        "reason_codes": list(dict.fromkeys(reason_codes)),
    }


def _valid_summary(summary):
    if not isinstance(summary, dict):
        return None, "missing_feature_summary"

    mean = _finite_number(summary.get("mean"))
    standard_deviation = _finite_number(summary.get("standard_deviation"))
    count = summary.get("count")

    if mean is None:
        return None, "invalid_feature_mean"
    if standard_deviation is None or standard_deviation < 0:
        return None, "invalid_feature_standard_deviation"
    if type(count) is not int or count < 1:
        return None, "invalid_feature_count"
    return {
        "mean": mean,
        "standard_deviation": standard_deviation,
        "count": count,
    }, None


def _valid_frequency_windows(windows):
    if not isinstance(windows, list):
        return None, "missing_feature_summary"
    values = []
    for window in windows:
        if not isinstance(window, dict):
            return None, "malformed_frequency_window"
        per_minute = _finite_number(window.get("per_minute"))
        if per_minute is None or per_minute < 0:
            return None, "invalid_frequency_window"
        values.append({
            "per_minute": per_minute,
            "observation_window_ms": _finite_number(
                window.get("observation_window_ms")
            ),
        })
    if not values:
        return None, "missing_feature_summary"
    return values, None


def _valid_consistency(consistency, feature_key, expected_method):
    record = consistency.get(feature_key)
    if not isinstance(record, dict):
        return None, "missing_consistency_metadata"
    if record.get("method") != expected_method:
        return None, "invalid_consistency_method"
    if record.get("consistent") is not True:
        return None, "inconsistent_feature_metadata"

    session_count = record.get("session_count")
    if type(session_count) is not int or session_count < 1:
        return None, "invalid_consistency_session_count"

    if expected_method == "coefficient_of_variation":
        coefficient = _finite_number(record.get("coefficient_of_variation"))
        if coefficient is None or coefficient < 0:
            return None, "invalid_consistency_dispersion"
    else:
        dispersion = _finite_number(record.get("dispersion"))
        if dispersion is None or dispersion < 0:
            return None, "invalid_consistency_dispersion"
    return dict(record), None


def load_established_behavioral_baseline(profile):
    """Validate and deep-copy the numeric established baseline nested in a profile."""
    if not isinstance(profile, dict):
        return _unavailable(["missing_profile"])
    if profile.get("version") != BEHAVIORAL_PROFILE_VERSION:
        return _unavailable(["unsupported_profile_version"])
    if profile.get("status") not in {"provisional", "established"}:
        return _unavailable(["invalid_profile_status"])

    baseline = profile.get("baseline")
    if not isinstance(baseline, dict):
        return _unavailable(["missing_baseline"])
    if baseline.get("version") != BEHAVIORAL_BASELINE_VERSION:
        return _unavailable(["unsupported_baseline_version"])
    if baseline.get("status") not in {"provisional", "established"}:
        return _unavailable(["invalid_baseline_status"])
    if profile.get("status") != baseline.get("status"):
        return _unavailable(["profile_baseline_status_mismatch"])
    if profile.get("status") != "established":
        return _unavailable(["provisional_profile"])

    features = baseline.get("features")
    consistency = baseline.get("consistency")
    if not isinstance(features, dict):
        return _unavailable(["missing_feature_structures"])
    if not isinstance(consistency, dict):
        return _unavailable(["missing_consistency_metadata"])
    if not features:
        return _unavailable(["missing_feature_summaries"])

    snapshot_features = {}
    snapshot_consistency = {}
    reason_codes = []

    for (category, feature), expected_method in SUPPORTED_FEATURES.items():
        category_features = features.get(category)
        if not isinstance(category_features, dict):
            continue
        if feature not in category_features:
            continue

        if category == "blink" and feature == "frequency_per_minute":
            value, reason = _valid_frequency_windows(
                category_features[feature]
            )
            if reason:
                reason_codes.append(reason)
                continue
        else:
            value, reason = _valid_summary(category_features[feature])
            if reason:
                reason_codes.append(reason)
                continue

        feature_key = f"{category}.{feature}"
        metric, consistency_reason = _valid_consistency(
            consistency,
            feature_key,
            expected_method,
        )
        if consistency_reason:
            reason_codes.append(consistency_reason)
            continue

        snapshot_features.setdefault(category, {})[feature] = copy.deepcopy(value)
        snapshot_consistency[feature_key] = copy.deepcopy(metric)

    if not snapshot_features:
        return _unavailable(reason_codes or ["missing_feature_summaries"])

    snapshot = {
        "profile_version": BEHAVIORAL_PROFILE_VERSION,
        "baseline_version": BEHAVIORAL_BASELINE_VERSION,
        "status": "established",
        "features": copy.deepcopy(snapshot_features),
        "consistency": copy.deepcopy(snapshot_consistency),
    }
    return {
        "status": "available",
        "snapshot": snapshot,
        "reason_codes": list(dict.fromkeys(reason_codes)),
    }


def load_established_behavioral_baseline_from_collection(
    users_collection,
    phone,
):
    """Read one user document through the existing collection, without writes."""
    try:
        user = users_collection.find_one({"phone": phone})
    except Exception:
        # Database lookup is an unavailable-data case, not a behavioural result.
        return _unavailable(["database_lookup_failed"])
    if not isinstance(user, dict):
        return _unavailable(["missing_profile"])
    return load_established_behavioral_baseline(
        user.get("behavioral_profile")
    )
