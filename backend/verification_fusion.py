"""Fused per-participant verification result.

This is the ONE place for the fusion weights and thresholds. All values are
engineering defaults, not empirically calibrated; each can be overridden by
the environment variable named next to it.

Rules:
- Identity match is a gate: not verified -> UNVERIFIED, no score computed.
- The score is a weighted mean over the signals that are AVAILABLE, with the
  weights renormalized over what is present. A missing signal is never
  substituted with 0 or 1.
- CHECKING only while the verification window is open, or while a
  baseline exists but valid data is temporarily short.
- After the window, a participant with no usable baseline (ID_MISMATCH,
  NO_BASELINE, BASELINE_PROVISIONAL) is UNVERIFIED with that reason: no
  amount of waiting can produce a behavioral comparison for them.

Each signal is a consistency value in [0, 1] where 1 means "consistent with
a genuine, enrolled participant". The score never leaves the server.
"""

import math
import os


def _read_float(name, default, low, high):
    value = os.getenv(name)
    if value is None:
        return float(default)
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RuntimeError(f"{name} must be a number") from exc
    if not math.isfinite(number) or not low <= number <= high:
        raise RuntimeError(f"{name} must be between {low} and {high}")
    return number


# Behavioral consistency against the enrolled baseline carries the most
# weight; GenConViT is advisory (uncalibrated raw model output).
FUSION_WEIGHTS = {
    "behavioral": _read_float("DEEPSHIELD_FUSION_WEIGHT_BEHAVIORAL", 0.8, 0.0, 1.0),
    "genconvit": _read_float("DEEPSHIELD_FUSION_WEIGHT_GENCONVIT", 0.2, 0.0, 1.0),
}
# Below this much available weight there is not enough evidence. At 0.5 the
# behavioral signal must be present: GenConViT alone (0.2) never decides.
FUSION_MIN_AVAILABLE_WEIGHT = _read_float(
    "DEEPSHIELD_FUSION_MIN_AVAILABLE_WEIGHT", 0.5, 0.0, 1.0
)
# Fused score at or above this -> VERIFIED, below -> UNVERIFIED.
FUSION_VERIFIED_MIN_SCORE = _read_float(
    "DEEPSHIELD_FUSION_VERIFIED_MIN_SCORE", 0.5, 0.0, 1.0
)
# Seconds of observation on the current camera track before any verdict.
VERIFICATION_WINDOW_SECONDS = _read_float(
    "DEEPSHIELD_VERIFICATION_WINDOW_SECONDS", 15.0, 1.0, 600.0
)
# A behavioral assessment older than this no longer counts as available.
BEHAVIORAL_SIGNAL_MAX_AGE_SECONDS = _read_float(
    "DEEPSHIELD_FUSION_BEHAVIORAL_MAX_AGE_SECONDS", 5.0, 0.5, 60.0
)

CHECKING = "checking"
VERIFIED = "verified"
UNVERIFIED = "unverified"
STATUSES = frozenset({CHECKING, VERIFIED, UNVERIFIED})

REASON_IDENTITY_NOT_VERIFIED = "identity_not_verified"
REASON_WINDOW_OPEN = "verification_window_open"
REASON_INSUFFICIENT_SIGNALS = "insufficient_signals"
REASON_SCORE_PASSED = "fused_score_passed"
REASON_SCORE_BELOW_THRESHOLD = "fused_score_below_threshold"
# Same codes as the deviation reasons in livekit_monitoring.py.
REASON_ID_MISMATCH = "ID_MISMATCH"
REASON_NO_BASELINE = "NO_BASELINE"
REASON_BASELINE_PROVISIONAL = "BASELINE_PROVISIONAL"
BASELINE_UNAVAILABLE_REASONS = frozenset({
    REASON_ID_MISMATCH,
    REASON_NO_BASELINE,
    REASON_BASELINE_PROVISIONAL,
})
REASONS = frozenset({
    *BASELINE_UNAVAILABLE_REASONS,
    REASON_IDENTITY_NOT_VERIFIED,
    REASON_WINDOW_OPEN,
    REASON_INSUFFICIENT_SIGNALS,
    REASON_SCORE_PASSED,
    REASON_SCORE_BELOW_THRESHOLD,
})


def _unit(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        return None
    return number


def fuse_verification(
    identity_status,
    signals,
    window_elapsed_seconds,
    *,
    baseline_unavailable_reason=None,
    weights=None,
    min_available_weight=None,
    verified_min_score=None,
    window_seconds=None,
):
    """Return {"status", "reason", "score", "available_weight", "signals_used"}.

    ``signals`` maps a signal name to its consistency in [0, 1], or None when
    the signal is unavailable. ``baseline_unavailable_reason`` is one of
    BASELINE_UNAVAILABLE_REASONS when the participant has no usable
    behavioral baseline. ``score`` is None unless one was computed.
    """
    weights = FUSION_WEIGHTS if weights is None else weights
    min_available_weight = (
        FUSION_MIN_AVAILABLE_WEIGHT
        if min_available_weight is None
        else min_available_weight
    )
    verified_min_score = (
        FUSION_VERIFIED_MIN_SCORE if verified_min_score is None else verified_min_score
    )
    window_seconds = (
        VERIFICATION_WINDOW_SECONDS if window_seconds is None else window_seconds
    )

    available = {}
    for name, value in (signals or {}).items():
        weight = weights.get(name, 0.0)
        consistency = _unit(value)
        if consistency is not None and weight > 0:
            available[name] = (weight, consistency)
    available_weight = sum(weight for weight, _value in available.values())
    used = sorted(available)

    def result(status, reason, score=None):
        # Per-signal detail for server-side analysis (CSV log) only. A
        # contribution is weight-renormalized and exists only with a score.
        detail = {}
        for name in sorted({*weights, *(signals or {})}):
            weight, value = available.get(name, (weights.get(name, 0.0), None))
            detail[name] = {
                "value": value,
                "weight": weight,
                "contribution": (
                    weight / available_weight * value
                    if score is not None and value is not None
                    else None
                ),
            }
        return {
            "status": status,
            "reason": reason,
            "score": score,
            "available_weight": available_weight,
            "signals_used": list(used),
            "signals": detail,
        }

    if identity_status != "verified":
        return result(UNVERIFIED, REASON_IDENTITY_NOT_VERIFIED)

    elapsed = _unit_free_seconds(window_elapsed_seconds)
    if elapsed is None or elapsed < window_seconds:
        return result(CHECKING, REASON_WINDOW_OPEN)
    if baseline_unavailable_reason in BASELINE_UNAVAILABLE_REASONS:
        return result(UNVERIFIED, baseline_unavailable_reason)
    if available_weight <= 0 or available_weight < min_available_weight:
        return result(CHECKING, REASON_INSUFFICIENT_SIGNALS)

    score = sum(weight * value for weight, value in available.values()) / available_weight
    if score >= verified_min_score:
        return result(VERIFIED, REASON_SCORE_PASSED, score)
    return result(UNVERIFIED, REASON_SCORE_BELOW_THRESHOLD, score)


def _unit_free_seconds(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def public_result(fused):
    """The only part of a fused result that may be sent to clients."""
    return {"status": fused["status"], "reason": fused["reason"]}


def _debug_enabled_from(environ, app_env):
    raw = str(environ.get("DEEPSHIELD_VERIFICATION_DEBUG", "")).strip().lower()
    if not raw:
        return app_env == "development"
    return raw in {"1", "true", "yes", "on"}


def debug_enabled(environ=None, app_env=None):
    """Whether debug_result() may leave the server.

    DEEPSHIELD_VERIFICATION_DEBUG=true/false; unset means on only when
    APP_ENV=development. The ?debug=1 page parameter is client-controlled,
    so it can only choose to SHOW what the server already chose to send.
    """
    environ = os.environ if environ is None else environ
    if app_env is None:
        app_env = str(environ.get("APP_ENV", "production")).strip().lower()
    return _debug_enabled_from(environ, app_env)


def debug_result(fused, baseline_detail=()):
    """Score detail for the ?debug=1 monitoring panel. Never sent to clients
    unless debug_enabled(); public_result() stays the only default output."""
    return {
        "score": fused.get("score"),
        "available_weight": fused.get("available_weight"),
        "min_available_weight": FUSION_MIN_AVAILABLE_WEIGHT,
        "verified_min_score": FUSION_VERIFIED_MIN_SCORE,
        "signals": {
            name: {
                "value": detail.get("value"),
                "weight": detail.get("weight"),
                "contribution": detail.get("contribution"),
            }
            for name, detail in (fused.get("signals") or {}).items()
        },
        "baseline_detail": [str(item) for item in baseline_detail],
    }
