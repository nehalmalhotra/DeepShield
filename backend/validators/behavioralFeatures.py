import math
import os

from validators.landmarkUtils import (
    BlinkCycleDetector,
    LEFT_EYE_EAR_POINTS,
    LM,
    RIGHT_EYE_EAR_POINTS,
    getMAR,
    getNormalizedEAR,
    getPitch,
    getRoll,
    getYaw,
)


def _read_float(name, default):
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be a number") from exc


BEHAVIORAL_MIN_OBSERVATION_WINDOW_MS = _read_float(
    "BEHAVIORAL_MIN_OBSERVATION_WINDOW_MS", 1000.0
)
if (
    not math.isfinite(BEHAVIORAL_MIN_OBSERVATION_WINDOW_MS)
    or BEHAVIORAL_MIN_OBSERVATION_WINDOW_MS <= 0
):
    raise RuntimeError("invalid_behavioral_minimum_observation_window")

# Configurable extraction defaults, not identity or liveness decision
# thresholds; they are not empirically validated for every camera.
BEHAVIORAL_CLOSED_EAR_THRESHOLD = _read_float(
    "BEHAVIORAL_CLOSED_EAR_THRESHOLD", 0.12
)
BEHAVIORAL_OPEN_EAR_THRESHOLD = _read_float(
    "BEHAVIORAL_OPEN_EAR_THRESHOLD", 0.20
)
if (
    not math.isfinite(BEHAVIORAL_CLOSED_EAR_THRESHOLD)
    or not math.isfinite(BEHAVIORAL_OPEN_EAR_THRESHOLD)
    or BEHAVIORAL_CLOSED_EAR_THRESHOLD < 0
    or BEHAVIORAL_OPEN_EAR_THRESHOLD <= BEHAVIORAL_CLOSED_EAR_THRESHOLD
):
    raise RuntimeError("invalid_behavioral_EAR_threshold_configuration")

_REQUIRED_LANDMARKS = tuple(sorted({
    *LEFT_EYE_EAR_POINTS,
    *RIGHT_EYE_EAR_POINTS,
    LM["MOUTH_LEFT"],
    LM["MOUTH_RIGHT"],
    LM["UPPER_LIP"],
    LM["LOWER_LIP"],
    LM["NOSE_TIP"],
    LM["LEFT_CHEEK"],
    LM["RIGHT_CHEEK"],
    LM["FOREHEAD"],
    LM["CHIN"],
}))
_MIN_GEOMETRY_SPAN = 1e-4


def _coordinates(point):
    if hasattr(point, "x") and hasattr(point, "y"):
        x, y = float(point.x), float(point.y)
        z = float(point.z) if hasattr(point, "z") else 0.0
    else:
        x, y = float(point[0]), float(point[1])
        z = float(point[2]) if len(point) > 2 else 0.0
    return x, y, z


def validate_frame_quality(landmarks, boundary_tolerance=0.05):
    """Check that the landmarks needed by the feature formulas are usable.

    MediaPipe Face Mesh's normalized landmarks do not provide a useful
    per-point confidence score here, so this validates availability,
    finiteness, broad image bounds, and non-degenerate face geometry.
    """
    boundary_tolerance = float(boundary_tolerance)
    if not math.isfinite(boundary_tolerance) or boundary_tolerance < 0:
        raise ValueError("invalid_boundary_tolerance")

    reasons = []
    if landmarks is None:
        return {"valid": False, "reasons": ("landmarks_missing",)}

    try:
        landmark_count = len(landmarks)
    except TypeError:
        return {"valid": False, "reasons": ("landmarks_invalid",)}

    if landmark_count <= _REQUIRED_LANDMARKS[-1]:
        return {"valid": False, "reasons": ("insufficient_landmarks",)}

    points = {}
    for index in _REQUIRED_LANDMARKS:
        try:
            point = _coordinates(landmarks[index])
        except (AttributeError, IndexError, TypeError, ValueError, OverflowError):
            reasons.append("invalid_landmark_coordinates")
            continue
        if not all(math.isfinite(value) for value in point):
            reasons.append("non_finite_landmark")
            continue
        x, y, _ = point
        if (
            x < -boundary_tolerance or x > 1.0 + boundary_tolerance
            or y < -boundary_tolerance or y > 1.0 + boundary_tolerance
        ):
            reasons.append("landmark_out_of_frame")
        points[index] = point

    face_width = None
    if len(points) == len(_REQUIRED_LANDMARKS):
        face_width = abs(points[LM["LEFT_CHEEK"]][0] - points[LM["RIGHT_CHEEK"]][0])
        face_height = abs(points[LM["FOREHEAD"]][1] - points[LM["CHIN"]][1])
        mouth_width = abs(points[LM["MOUTH_LEFT"]][0] - points[LM["MOUTH_RIGHT"]][0])
        eye_widths = [
            math.hypot(
                points[outer][0] - points[inner][0],
                points[outer][1] - points[inner][1],
            )
            for outer, inner in (
                (LEFT_EYE_EAR_POINTS[0], LEFT_EYE_EAR_POINTS[3]),
                (RIGHT_EYE_EAR_POINTS[0], RIGHT_EYE_EAR_POINTS[3]),
            )
        ]
        left_eye_center_x = (
            points[LEFT_EYE_EAR_POINTS[0]][0]
            + points[LEFT_EYE_EAR_POINTS[3]][0]
        ) / 2.0
        right_eye_center_x = (
            points[RIGHT_EYE_EAR_POINTS[0]][0]
            + points[RIGHT_EYE_EAR_POINTS[3]][0]
        ) / 2.0
        eye_separation = abs(right_eye_center_x - left_eye_center_x)
        if face_width <= _MIN_GEOMETRY_SPAN:
            reasons.append("degenerate_face_width")
        if face_height <= _MIN_GEOMETRY_SPAN:
            reasons.append("degenerate_face_height")
        if mouth_width <= _MIN_GEOMETRY_SPAN:
            reasons.append("degenerate_mouth_width")
        if any(width <= _MIN_GEOMETRY_SPAN for width in eye_widths):
            reasons.append("degenerate_eye_width")
        if eye_separation <= _MIN_GEOMETRY_SPAN:
            reasons.append("degenerate_eye_separation")

    return {
        "valid": not reasons,
        "reasons": tuple(sorted(set(reasons))),
        "face_width": face_width,
    }


class BehavioralFeatureExtractor:
    """Extract timestamped per-frame facial features without making decisions.

    Yaw and pitch are existing face-relative geometric proxies, not calibrated
    angles. Roll is reported in degrees. EAR segmentation defaults are
    configurable and intended to be tuned for the capture setup.
    """

    def __init__(
        self,
        closed_ear_threshold=BEHAVIORAL_CLOSED_EAR_THRESHOLD,
        open_ear_threshold=BEHAVIORAL_OPEN_EAR_THRESHOLD,
        max_frame_gap_ms=1500,
        minimum_window_ms=BEHAVIORAL_MIN_OBSERVATION_WINDOW_MS,
        boundary_tolerance=0.05,
    ):
        self.closed_ear_threshold = float(closed_ear_threshold)
        self.open_ear_threshold = float(open_ear_threshold)
        if (
            not math.isfinite(self.closed_ear_threshold)
            or not math.isfinite(self.open_ear_threshold)
            or self.closed_ear_threshold < 0
            or self.open_ear_threshold <= self.closed_ear_threshold
        ):
            raise ValueError("invalid_blink_thresholds")
        if (
            not math.isfinite(float(max_frame_gap_ms))
            or not math.isfinite(float(minimum_window_ms))
            or max_frame_gap_ms <= 0
            or minimum_window_ms <= 0
            or not math.isfinite(float(boundary_tolerance))
            or boundary_tolerance < 0
        ):
            raise ValueError("invalid_observation_window")

        self.max_frame_gap_ms = float(max_frame_gap_ms)
        self.minimum_window_ms = float(minimum_window_ms)
        self.boundary_tolerance = float(boundary_tolerance)
        self._reset_window()

    def _reset_window(self):
        self.blink_detector = BlinkCycleDetector(
            closed_threshold=self.closed_ear_threshold,
            open_threshold=self.open_ear_threshold,
            require_initial_open=True,
        )
        self.window_started_ms = None
        self.last_timestamp_ms = None
        self.blink_events = []

    def process(self, landmarks, timestamp_ms):
        quality = validate_frame_quality(
            landmarks, boundary_tolerance=self.boundary_tolerance
        )
        try:
            timestamp = float(timestamp_ms)
        except (TypeError, ValueError, OverflowError):
            timestamp = math.nan

        if not math.isfinite(timestamp):
            quality = {
                **quality,
                "valid": False,
                "reasons": tuple(sorted(set(quality["reasons"] + ("invalid_timestamp",)))),
            }
        elif self.last_timestamp_ms is not None:
            delta = timestamp - self.last_timestamp_ms
            if delta <= 0:
                quality = {
                    **quality,
                    "valid": False,
                    "reasons": tuple(sorted(set(
                        quality["reasons"] + ("non_monotonic_timestamp",)
                    ))),
                }
            elif delta > self.max_frame_gap_ms:
                self._reset_window()

        if not quality["valid"]:
            self._reset_window()
            return self._empty_observation(timestamp_ms, quality)

        if self.window_started_ms is None:
            self.window_started_ms = timestamp

        ear = getNormalizedEAR(landmarks)
        mar = getMAR(landmarks)
        head_pose = {
            "yaw": getYaw(landmarks),
            "pitch": getPitch(landmarks),
            "roll_degrees": getRoll(landmarks),
        }

        blink_event = None
        if self.blink_detector.feed(ear, timestamp):
            blink_event = dict(self.blink_detector.last_event)
            self.blink_events.append(blink_event)

        self.last_timestamp_ms = timestamp
        observation_window_ms = timestamp - self.window_started_ms
        frequency_hz = None
        frequency_per_minute = None
        if observation_window_ms >= self.minimum_window_ms:
            window_seconds = observation_window_ms / 1000.0
            frequency_hz = len(self.blink_events) / window_seconds
            frequency_per_minute = frequency_hz * 60.0

        return {
            "timestamp_ms": timestamp,
            "quality": quality,
            "ear": ear,
            "mar": mar,
            "head_pose": head_pose,
            "blink_event": blink_event,
            "blink_count": len(self.blink_events),
            "observation_window_ms": observation_window_ms,
            "blink_frequency_hz": frequency_hz,
            "blink_frequency_per_minute": frequency_per_minute,
        }

    @staticmethod
    def _empty_observation(timestamp_ms, quality):
        return {
            "timestamp_ms": timestamp_ms,
            "quality": quality,
            "ear": None,
            "mar": None,
            "head_pose": None,
            "blink_event": None,
            "blink_count": 0,
            "observation_window_ms": 0.0,
            "blink_frequency_hz": None,
            "blink_frequency_per_minute": None,
        }
