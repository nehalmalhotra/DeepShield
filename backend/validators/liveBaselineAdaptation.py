"""Adapt an enrolled behavioural baseline to the conditions of one call.

The enrolled baseline is recorded close to the camera, in good light and
frontal. In a call the same person sits further away, in other light, behind
video compression, so their eye/mouth ratios and head-pose proxies sit at a
slightly different point. Compared with the enrollment baseline as is, that
offset reads as deviation, and genuine participants scored 0.4-0.6.

During the first ADAPT_SECONDS of a camera track, each analysed frame is
collected while the participant is independently trusted (face match high,
latest liveness check passed: the caller decides). When the window closes
with enough samples, each feature's baseline mean is moved ADAPT_WEIGHT of
the way to the call's mean and its spread widened to the larger of the two.
The adapted baseline is then fixed for the rest of the track: it does not
keep drifting towards whoever is on camera later.

Engineering defaults, not calibrated values.
"""

import math
import os


def _read_float(name, default, low, high):
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return float(default)
    try:
        value = float(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be a number") from exc
    if not (math.isfinite(value) and low <= value <= high):
        raise RuntimeError(f"{name} must be between {low} and {high}")
    return value


ADAPT_SECONDS = _read_float("DEEPSHIELD_BEHAVIORAL_ADAPT_SECONDS", 25.0, 0.0, 300.0)
ADAPT_MIN_SAMPLES = int(_read_float("DEEPSHIELD_BEHAVIORAL_ADAPT_MIN_SAMPLES", 30, 2, 10000))
ADAPT_WEIGHT = _read_float("DEEPSHIELD_BEHAVIORAL_ADAPT_WEIGHT", 0.8, 0.0, 1.0)

# measurement key -> (baseline group, baseline feature)
ADAPTED_FEATURES = {
    "ear": ("eye", "normalized_ear"),
    "mar": ("mouth", "mar"),
    "yaw": ("head_movement", "yaw_proxy"),
    "pitch": ("head_movement", "pitch_proxy"),
    "roll": ("head_movement", "roll_degrees"),
}

COLLECTING = "collecting"
ADAPTED = "adapted"
NOT_ADAPTED = "not_adapted"


def _finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _mean_std(values):
    mean = sum(values) / len(values)
    return mean, math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))


class LiveBaselineAdapter:
    """Per-track collector; see the module docstring."""

    def __init__(self, seconds=None, min_samples=None, weight=None):
        self.seconds = ADAPT_SECONDS if seconds is None else float(seconds)
        self.min_samples = ADAPT_MIN_SAMPLES if min_samples is None else int(min_samples)
        self.weight = ADAPT_WEIGHT if weight is None else float(weight)
        self.reset(None)

    def reset(self, started_at):
        self.started_at = started_at
        self.samples = {key: [] for key in ADAPTED_FEATURES}
        self.status = COLLECTING if self.seconds > 0 else NOT_ADAPTED
        self.adapted = None
        self.shifts = {}

    def observe(self, now, measurements, trusted):
        """Add one valid frame's measurements (ear, mar, head_pose yaw /
        pitch / roll) while collecting, trusted and inside the window. The
        caller closes the window with finish() once due()."""
        if (
            self.status != COLLECTING
            or self.started_at is None
            or now - self.started_at > self.seconds
            or not trusted
            or not isinstance(measurements, dict)
        ):
            return
        pose = measurements.get("head_pose") or {}
        values = {
            "ear": measurements.get("ear"),
            "mar": measurements.get("mar"),
            "yaw": pose.get("yaw"),
            "pitch": pose.get("pitch"),
            "roll": pose.get("roll"),
        }
        for key, value in values.items():
            number = _finite(value)
            if number is not None:
                self.samples[key].append(number)

    def due(self, now):
        return (
            self.status == COLLECTING
            and self.started_at is not None
            and now - self.started_at > self.seconds
        )

    def finish(self, baseline):
        """Close the window and build the adapted baseline from ``baseline``
        (the risk-assessment baseline dict). Returns the new status."""
        if self.status != COLLECTING:
            return self.status
        if not isinstance(baseline, dict) or not isinstance(baseline.get("baseline"), dict):
            self.status = NOT_ADAPTED
            return self.status
        nested = baseline["baseline"]
        features = nested.get("features") or {}
        new_features = {group: dict(values) for group, values in features.items()
                        if isinstance(values, dict)}
        shifts = {}
        for key, (group, name) in ADAPTED_FEATURES.items():
            values = self.samples[key]
            summary = (features.get(group) or {}).get(name)
            if len(values) < self.min_samples or not isinstance(summary, dict):
                continue
            enrolled_mean = _finite(summary.get("mean"))
            if enrolled_mean is None:
                continue
            call_mean, call_std = _mean_std(values)
            enrolled_std = _finite(summary.get("standard_deviation"))
            mean = enrolled_mean + self.weight * (call_mean - enrolled_mean)
            if key in {"ear", "mar"} and mean <= 0:
                continue
            new_features.setdefault(group, {})[name] = {
                **summary,
                "mean": mean,
                "standard_deviation": max(
                    call_std, enrolled_std if enrolled_std is not None else 0.0
                ),
            }
            shifts[key] = (enrolled_mean, mean, len(values))
        if not shifts:
            self.status = NOT_ADAPTED
            return self.status
        self.adapted = {
            **baseline,
            "baseline": {**nested, "features": new_features},
        }
        self.shifts = shifts
        self.status = ADAPTED
        return self.status

    def baseline(self, enrolled):
        """The baseline to assess against now."""
        return self.adapted if self.status == ADAPTED else enrolled


# Landmark noise grows when the face is small in the frame or the light is
# dim, and the ratios (EAR, MAR, yaw/pitch proxies) jitter more than at
# enrollment. The features are already ratios of face-relative distances
# (independent of face size), so "normalising" for size and light means
# widening the tolerance for that extra noise: deviation is divided by
# condition_tolerance(). 1.0 for a face at least TOLERANCE_FACE_PX wide in a
# face region at least TOLERANCE_LUMA bright, up to TOLERANCE_MAX.
TOLERANCE_FACE_PX = 160.0
TOLERANCE_FACE_SPAN_PX = 100.0
TOLERANCE_LUMA = 90.0
TOLERANCE_LUMA_SPAN = 60.0
TOLERANCE_MAX = 2.0


def condition_tolerance(face_width_px, face_luma):
    """(tolerance, size_factor, light_factor). Unknown inputs count as 1."""
    size_factor = 1.0
    width = _finite(face_width_px)
    if width is not None:
        size_factor += 0.5 * min(1.0, max(0.0, (TOLERANCE_FACE_PX - width) / TOLERANCE_FACE_SPAN_PX))
    light_factor = 1.0
    luma = _finite(face_luma)
    if luma is not None:
        light_factor += 0.5 * min(1.0, max(0.0, (TOLERANCE_LUMA - luma) / TOLERANCE_LUMA_SPAN))
    return min(TOLERANCE_MAX, size_factor * light_factor), size_factor, light_factor
