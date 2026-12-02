"""Fused per-participant verification result.

This is the ONE place for the fusion weights and thresholds. All values are
engineering defaults, not empirically calibrated; each can be overridden by
the environment variable named next to it.

Rules:
- Identity match is a gate: not verified -> UNVERIFIED, no score computed.
- Hard overrides, also without a score: a join face mismatch, or a latest
  liveness challenge that failed or timed out -> UNVERIFIED.
- The score is a weighted mean over the signals that are AVAILABLE, with the
  weights renormalized over what is present. A missing signal is never
  substituted with 0 or 1.
- CHECKING only while the verification window is open, or while a
  baseline exists but valid data is temporarily short.
- After the window, a participant with no usable baseline (ID_MISMATCH,
  NO_BASELINE, BASELINE_PROVISIONAL) is UNVERIFIED with that reason: no
  amount of waiting can produce a behavioral comparison for them.

Each signal is a consistency value in [0, 1] where 1 means "consistent with
a genuine, enrolled participant":
- face_match: 1 - face_distance / JOIN_FACE_MATCH_THRESHOLD, clamped to [0, 1]
  (join distance, refreshed during the call by the LiveKit monitor).
- behavioral: 1 - live behavioral deviation from the enrolled baseline.
- genconvit: the GenConViT advisory consistency (shown as "deepfake").
- liveness: mean of the last LIVENESS_HISTORY_N challenge outcomes
  (join gaze pass and in-call passes = 1, failures/timeouts = 0).
- appearance: the appearance checks' combined score (appearance/,
  docs/CONTRACTS.md). Weight 0 by default, so it has no effect until both
  it and a check's own weight are set; not on the Trust Dashboard yet.

The badge (badge_for) and the rounded per-signal scores (public_dashboard)
are shared with every member of the room for the Trust Dashboard. Raw face
distances, encodings, landmarks, logits and baseline statistics never are;
the per-signal contributions stay behind debug_enabled().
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
# weight; GenConViT is advisory (uncalibrated raw model output). Internal
# signal names; public_dashboard() reports "genconvit" as "deepfake".
FUSION_WEIGHTS = {
    "face_match": _read_float("DEEPSHIELD_FUSION_WEIGHT_FACE_MATCH", 0.30, 0.0, 1.0),
    "behavioral": _read_float("DEEPSHIELD_FUSION_WEIGHT_BEHAVIORAL", 0.35, 0.0, 1.0),
    "genconvit": _read_float("DEEPSHIELD_FUSION_WEIGHT_GENCONVIT", 0.15, 0.0, 1.0),
    "liveness": _read_float("DEEPSHIELD_FUSION_WEIGHT_LIVENESS", 0.20, 0.0, 1.0),
    "appearance": _read_float("DEEPSHIELD_FUSION_WEIGHT_APPEARANCE", 0.0, 0.0, 1.0),
}
# Below this much available weight there is not enough evidence. At 0.55 no
# single signal decides, and neither do face match + liveness alone (0.50),
# which are known from join onwards: live behavioral evidence (or GenConViT
# on top of both) is needed as well.
FUSION_MIN_AVAILABLE_WEIGHT = _read_float(
    "DEEPSHIELD_FUSION_MIN_AVAILABLE_WEIGHT", 0.55, 0.0, 1.0
)
# Badge thresholds on the fused score. YELLOW's lower bound IS the verified
# threshold, so the CHECKING/VERIFIED/UNVERIFIED status and the badge always
# agree. DEEPSHIELD_FUSION_VERIFIED_MIN_SCORE is the older name; the badge
# name wins when both are set.
BADGE_YELLOW_MIN = _read_float(
    "DEEPSHIELD_BADGE_YELLOW_MIN",
    _read_float("DEEPSHIELD_FUSION_VERIFIED_MIN_SCORE", 0.5, 0.0, 1.0),
    0.0,
    1.0,
)
BADGE_GREEN_MIN = _read_float("DEEPSHIELD_BADGE_GREEN_MIN", 0.80, 0.0, 1.0)
if BADGE_GREEN_MIN < BADGE_YELLOW_MIN:
    raise RuntimeError(
        "DEEPSHIELD_BADGE_GREEN_MIN must be >= DEEPSHIELD_BADGE_YELLOW_MIN"
    )
# Fused score at or above this -> VERIFIED, below -> UNVERIFIED (single
# computation; in a call ScoreStabilizer adds smoothing and hysteresis).
FUSION_VERIFIED_MIN_SCORE = BADGE_YELLOW_MIN
# In-call hysteresis (ScoreStabilizer): a participant becomes VERIFIED only
# once the smoothed score is >= threshold + margin, and UNVERIFIED only once
# it is <= threshold - margin; inside the band the previous state is kept.
# The smoothing is an exponential moving average with this time constant in
# seconds (0 = no smoothing). Defaults replayed against a real two-laptop
# call: 0 flips, against ~25 per participant with neither.
FUSION_HYSTERESIS_MARGIN = _read_float(
    "DEEPSHIELD_FUSION_HYSTERESIS_MARGIN", 0.05, 0.0, 0.5
)
FUSION_SMOOTHING_SECONDS = _read_float(
    "DEEPSHIELD_FUSION_SMOOTHING_SECONDS", 10.0, 0.0, 120.0
)
if not (
    FUSION_VERIFIED_MIN_SCORE - FUSION_HYSTERESIS_MARGIN >= 0.0
    and FUSION_VERIFIED_MIN_SCORE + FUSION_HYSTERESIS_MARGIN <= 1.0
):
    # Outside these bounds one side of the band is unreachable: nobody could
    # ever become verified, or nobody could ever drop to unverified.
    raise RuntimeError(
        "DEEPSHIELD_FUSION_HYSTERESIS_MARGIN must keep the verified threshold "
        "minus the margin at least 0 and plus the margin at most 1"
    )
# Liveness score = mean of this many most recent challenge outcomes.
LIVENESS_HISTORY_N = int(_read_float("DEEPSHIELD_LIVENESS_HISTORY", 3, 1, 50))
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
REASON_FACE_MISMATCH = "face_mismatch"
REASON_LIVENESS_FAILED = "liveness_challenge_failed"
# The last liveness check ended without enough camera evidence to judge it
# (final attempt "insufficient"): not a failure, but not verified either.
# Unverified with a YELLOW badge until a later check passes.
REASON_LIVENESS_INCONCLUSIVE = "liveness_check_inconclusive"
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
    REASON_FACE_MISMATCH,
    REASON_LIVENESS_FAILED,
    REASON_LIVENESS_INCONCLUSIVE,
})

GREEN = "green"
YELLOW = "yellow"
RED = "red"
GREY = "grey"
# Neutral wording: a badge describes the evidence, it never accuses anyone.
BADGE_LABELS = {
    GREEN: "Verified",
    YELLOW: "Uncertain",
    RED: "High risk",
    GREY: "Checking",
}
# Internal signal name -> name on the wire (public_dashboard).
PUBLIC_SIGNAL_NAMES = {
    "face_match": "face_match",
    "behavioral": "behavioral",
    "genconvit": "deepfake",
    "liveness": "liveness",
}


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
    join_face_mismatch=False,
    liveness_failed=False,
    liveness_inconclusive=False,
    weights=None,
    min_available_weight=None,
    verified_min_score=None,
    window_seconds=None,
):
    """Return {"status", "reason", "score", "available_weight", "signals_used"}.

    ``signals`` maps a signal name to its consistency in [0, 1], or None when
    the signal is unavailable. ``baseline_unavailable_reason`` is one of
    BASELINE_UNAVAILABLE_REASONS when the participant has no usable
    behavioral baseline. ``join_face_mismatch`` and ``liveness_failed`` are
    hard overrides (UNVERIFIED, no score). ``score`` is None unless one was
    computed.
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
    if join_face_mismatch:
        return result(UNVERIFIED, REASON_FACE_MISMATCH)
    if liveness_failed:
        return result(UNVERIFIED, REASON_LIVENESS_FAILED)
    if liveness_inconclusive:
        return result(UNVERIFIED, REASON_LIVENESS_INCONCLUSIVE)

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


SCORE_REASONS = frozenset({REASON_SCORE_PASSED, REASON_SCORE_BELOW_THRESHOLD})


class ScoreStabilizer:
    """Per-participant smoothing and hysteresis on top of fuse_verification().

    Only score-based results (SCORE_REASONS) are smoothed and held. Every
    other result passes through unchanged and at once: the identity gate,
    a join face mismatch, a failed / timed-out / inconclusive liveness
    check, the open window and a missing baseline. Those also reset the
    state, so after one the score has to earn VERIFIED again from scratch.
    INSUFFICIENT_SIGNALS (a short data gap) keeps the state; the EMA is
    time-based, so a long gap makes the next raw score dominate anyway.

    The returned result's "score" is the smoothed score (it drives the
    badge and the dashboard); "raw_score" is this computation's own.
    """

    def __init__(self, margin=None, smoothing_seconds=None, verified_min_score=None):
        self.margin = FUSION_HYSTERESIS_MARGIN if margin is None else margin
        self.smoothing_seconds = (
            FUSION_SMOOTHING_SECONDS if smoothing_seconds is None else smoothing_seconds
        )
        self.verified_min_score = (
            FUSION_VERIFIED_MIN_SCORE if verified_min_score is None else verified_min_score
        )
        self.reset()

    def reset(self):
        self.smoothed = None
        self.last_at = None
        self.status = None

    def apply(self, fused, now):
        """Return fused with status, reason and score stabilized. ``now`` is
        a monotonic time in seconds."""
        if fused.get("reason") not in SCORE_REASONS or fused.get("score") is None:
            if fused.get("reason") != REASON_INSUFFICIENT_SIGNALS:
                self.reset()
            return {**fused, "raw_score": fused.get("score")}
        raw = fused["score"]
        if self.smoothed is None or self.smoothing_seconds <= 0:
            smoothed = raw
        else:
            elapsed = max(0.0, now - self.last_at)
            alpha = 1.0 - math.exp(-elapsed / self.smoothing_seconds)
            smoothed = self.smoothed + alpha * (raw - self.smoothed)
        self.smoothed = smoothed
        self.last_at = now
        if smoothed >= self.verified_min_score + self.margin:
            status = VERIFIED
        elif smoothed <= self.verified_min_score - self.margin:
            status = UNVERIFIED
        else:
            # Inside the band: hold. Nothing to hold yet -> not verified; a
            # first verdict must clear the upper edge.
            status = self.status or UNVERIFIED
        self.status = status
        return {
            **fused,
            "status": status,
            "reason": REASON_SCORE_PASSED if status == VERIFIED else REASON_SCORE_BELOW_THRESHOLD,
            "score": smoothed,
            "raw_score": raw,
        }


def _unit_free_seconds(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def face_match_score(distance, threshold):
    """1 - distance / threshold clamped to [0, 1]; None when unknown.

    A distance at or beyond the threshold (a mismatch) maps to 0.
    """
    distance = _unit_free_seconds(distance)
    threshold = _unit_free_seconds(threshold)
    if distance is None or not threshold:
        return None
    return min(1.0, max(0.0, 1.0 - distance / threshold))


def liveness_score(outcomes, history=None):
    """Mean of the last ``history`` outcomes (1 pass, 0 fail/timeout), or
    None without any liveness evidence."""
    history = LIVENESS_HISTORY_N if history is None else history
    values = [
        value
        for value in (_unit(item) for item in (outcomes or ()))
        if value is not None
    ]
    recent = values[-history:]
    if not recent:
        return None
    return sum(recent) / len(recent)


def evidence_inputs(evidence):
    """(signals, overrides) from a call session's trust_evidence dict.

    signals: {"face_match", "liveness"} consistency values or None.
    overrides: keyword arguments for fuse_verification().
    """
    evidence = evidence if isinstance(evidence, dict) else {}
    outcomes = evidence.get("liveness_outcomes")
    outcomes = list(outcomes) if isinstance(outcomes, (list, tuple)) else []
    latest = _unit(outcomes[-1]) if outcomes else None
    return (
        {
            "face_match": face_match_score(
                evidence.get("face_distance"), evidence.get("face_threshold")
            ),
            "liveness": liveness_score(outcomes),
        },
        {
            "join_face_mismatch": evidence.get("join_face_mismatch") is True,
            "liveness_failed": latest == 0.0,
            "liveness_inconclusive": (
                latest != 0.0 and evidence.get("liveness_inconclusive") is True
            ),
        },
    )


def badge_for(fused, green_min=None):
    """GREEN / YELLOW / RED / GREY for a fused result. Pure.

    CHECKING -> GREY; UNVERIFIED because the last liveness check was
    inconclusive -> YELLOW; any other UNVERIFIED (identity gate, hard
    overrides, no usable baseline, score below BADGE_YELLOW_MIN) -> RED;
    VERIFIED -> GREEN at or above BADGE_GREEN_MIN, else YELLOW.
    """
    fused = fused or {}
    green_min = BADGE_GREEN_MIN if green_min is None else green_min
    if fused.get("status") == UNVERIFIED:
        if fused.get("reason") == REASON_LIVENESS_INCONCLUSIVE:
            return YELLOW
        return RED
    score = _unit(fused.get("score"))
    if fused.get("status") != VERIFIED or score is None:
        return GREY
    return GREEN if score >= green_min else YELLOW


def _round2(value):
    value = _unit(value)
    return None if value is None else round(value, 2)


def public_dashboard(fused, badge, updated_at=None):
    """The Trust Dashboard entry for one participant, shared with the room.

    Only rounded consistency scores, configured weights, the badge and the
    reason code: never raw distances, encodings, landmarks, logits or
    baseline statistics.
    """
    fused = fused or {}
    badge = badge if badge in BADGE_LABELS else GREY
    detail = fused.get("signals") or {}
    signals = {}
    for name, public_name in PUBLIC_SIGNAL_NAMES.items():
        item = detail.get(name) or {}
        score = _round2(item.get("value"))
        signals[public_name] = {
            "score": score,
            "available": score is not None,
            "weight": _round2(item.get("weight", FUSION_WEIGHTS.get(name, 0.0))) or 0.0,
        }
    return {
        "overall": _round2(fused.get("score")),
        "badge": badge,
        "label": BADGE_LABELS[badge],
        "reason": fused.get("reason"),
        "signals": signals,
        # No check_in_progress here: while a participant answers a liveness
        # check the dashboard keeps their held result and reveals nothing.
        "updated_at": updated_at,
    }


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
        "raw_score": fused.get("raw_score", fused.get("score")),
        "available_weight": fused.get("available_weight"),
        "min_available_weight": FUSION_MIN_AVAILABLE_WEIGHT,
        "verified_min_score": FUSION_VERIFIED_MIN_SCORE,
        "hysteresis_margin": FUSION_HYSTERESIS_MARGIN,
        "smoothing_seconds": FUSION_SMOOTHING_SECONDS,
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
