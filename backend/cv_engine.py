# Section 2 — real CV engine. extract_landmarks() runs MediaPipe Face Mesh;
# validate_prompt() delegates to the real facial-action engine in
# validators/ (livenessEngine.py, landmarkUtils.py, actionChecks.py,
# thresholds.py, promptMapping.py). The rest of the backend still imports
# ONLY the functions in this module — it never touches MediaPipe, the
# validators/ internals, or any model directly.
import math
import os
import threading
from collections import namedtuple

import cv2
import mediapipe as mp
import numpy as np

from gaze_config import GAZE_VERTICAL_MODE
from validators import landmarkUtils
from validators import thresholds as liveness_thresholds
from validators.livenessEngine import LivenessEngine

# ── Landmark format — the seam between extract_landmarks() and its two
# consumers in this module ───────────────────────────────────────────────
#
# estimate_gaze()/check_gaze_at_target() below index landmarks positionally
# (landmarks[i][0], [1]); validators/landmarkUtils.py (used by
# validate_prompt() -> LivenessEngine) indexes them by attribute
# (lm[i].x, .y). A namedtuple satisfies BOTH at once — it IS a tuple
# ([0]/[1] work) and also exposes named fields (.x/.y/.z work) — so
# extract_landmarks() returns a list of these and neither consumer needs
# its own conversion/adapter step.
Point = namedtuple("Point", ["x", "y", "z"])

_TOTAL_LANDMARKS = 478  # 468 face mesh points + 10 iris points (468-477)

# ── MediaPipe Face Mesh singleton ───────────────────────────────────────
# refine_landmarks=True is what makes the iris landmarks (468-477) exist at
# all — required by estimate_gaze(). FaceMesh.process() is not thread-safe,
# so every call goes through _face_mesh_lock.
# This shared instance serves enrollment and challenges. LiveKit monitoring
# gives every participant stream its own FaceLandmarkTracker instead, so one
# person's tracked face region is never carried into another person's frame.
def _new_face_mesh():
    return mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=2,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )


_face_mesh = _new_face_mesh()
_face_mesh_lock = threading.Lock()

# Hand inference is stateless across frames so one locked processor can be
# safely shared without carrying tracking state between call sessions.
_hands = mp.solutions.hands.Hands(
    static_image_mode=True,
    max_num_hands=2,
    min_detection_confidence=0.5,
)
_hands_lock = threading.Lock()

# The engine mutates per-call state; serialize calls to prevent concurrent
# prompt attempts from corrupting one another.
_liveness_engine = LivenessEngine()
_liveness_engine_lock = threading.Lock()


def extract_landmarks(frame_bgr):
    """Run MediaPipe Face Mesh on a BGR frame.

    Returns a list of _TOTAL_LANDMARKS (478) Point(x, y, z) landmarks
    (normalized [0,1] image coordinates; indices 468-477 are the iris,
    since refine_landmarks=True), or None if no face was found.
    """
    landmarks, _face_count = extract_landmarks_with_face_count(frame_bgr)
    return landmarks


def extract_landmarks_with_face_count(frame_bgr):
    """Return the first face's landmarks and a count capped at two."""
    if frame_bgr is None:
        return None, 0

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    with _face_mesh_lock:
        return _landmarks_with_face_count(_face_mesh, rgb)


def _landmarks_with_face_count(face_mesh, rgb):
    results = face_mesh.process(rgb)

    if not results.multi_face_landmarks:
        return None, 0

    raw_landmarks = results.multi_face_landmarks[0].landmark
    return [Point(lm.x, lm.y, lm.z) for lm in raw_landmarks], min(
        len(results.multi_face_landmarks), 2
    )


def _landmark_box_area(face_landmarks):
    """Area of the normalized bounding box around one face's landmarks."""
    xs = [point.x for point in face_landmarks.landmark]
    ys = [point.y for point in face_landmarks.landmark]
    return max(0.0, max(xs) - min(xs)) * max(0.0, max(ys) - min(ys))


def extract_primary_face(frame_bgr):
    """Enrollment face detection: the PRIMARY face plus what else was seen.

    Returns (landmarks of the largest face or None, face count capped at 2,
    second face's box area / primary face's box area, or None with fewer
    than two faces). Callers decide how big a second face must be to count:
    a small false detection in the background is not a second person.
    """
    if frame_bgr is None:
        return None, 0, None

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    with _face_mesh_lock:
        results = _face_mesh.process(rgb)
    faces = list(results.multi_face_landmarks or [])
    if not faces:
        return None, 0, None

    ranked = sorted(faces, key=_landmark_box_area, reverse=True)
    primary = ranked[0]
    ratio = None
    if len(ranked) > 1:
        primary_area = _landmark_box_area(primary)
        ratio = (
            _landmark_box_area(ranked[1]) / primary_area
            if primary_area > 0 else 1.0
        )
    landmarks = [Point(lm.x, lm.y, lm.z) for lm in primary.landmark]
    return landmarks, min(len(faces), 2), ratio


class FaceLandmarkTracker:
    """A private tracking-mode Face Mesh for exactly one video stream.

    Same model settings as the shared instance. Thread-safe; close() waits
    for an in-flight process() and releases the MediaPipe graph.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._face_mesh = _new_face_mesh()
        self._closed = False

    def process(self, frame_bgr):
        """Return (first face's landmarks or None, face count capped at 2)."""
        if frame_bgr is None:
            return None, 0
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        with self._lock:
            if self._closed:
                raise RuntimeError("face_landmark_tracker_closed")
            return _landmarks_with_face_count(self._face_mesh, rgb)

    @property
    def closed(self):
        return self._closed

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._face_mesh.close()


def face_crop_bounds(landmarks, width, height):
    """Return a padded pixel box around one validated face, or None if unusable."""
    if (
        isinstance(width, bool)
        or isinstance(height, bool)
        or not isinstance(width, int)
        or not isinstance(height, int)
        or width < 2
        or height < 2
        or not landmarks
    ):
        return None

    coordinates = np.asarray(
        [(point.x, point.y) for point in landmarks],
        dtype=np.float32,
    )
    if coordinates.ndim != 2 or coordinates.shape[1] != 2:
        return None
    if not np.isfinite(coordinates).all():
        return None

    x_min, y_min = coordinates.min(axis=0)
    x_max, y_max = coordinates.max(axis=0)
    x_min = float(np.clip(x_min, 0.0, 1.0)) * width
    x_max = float(np.clip(x_max, 0.0, 1.0)) * width
    y_min = float(np.clip(y_min, 0.0, 1.0)) * height
    y_max = float(np.clip(y_max, 0.0, 1.0)) * height
    face_width = x_max - x_min
    face_height = y_max - y_min
    if face_width < 2.0 or face_height < 2.0:
        return None

    pad_x = round(face_width * 0.15)
    pad_y = round(face_height * 0.15)
    left = max(0, int(x_min) - pad_x)
    right = min(width, int(np.ceil(x_max)) + pad_x)
    top = max(0, int(y_min) - pad_y)
    bottom = min(height, int(np.ceil(y_max)) + pad_y)
    if right - left < 2 or bottom - top < 2:
        return None
    return left, top, right, bottom


def extract_face_crop_rgb_from_bounds(frame_bgr, bounds):
    """Return an owned RGB crop for a validated face box."""
    if (
        not isinstance(frame_bgr, np.ndarray)
        or frame_bgr.ndim != 3
        or frame_bgr.shape[2] != 3
        or frame_bgr.dtype != np.uint8
        or frame_bgr.shape[0] < 2
        or frame_bgr.shape[1] < 2
        or not isinstance(bounds, tuple)
        or len(bounds) != 4
        or any(isinstance(value, bool) or not isinstance(value, int) for value in bounds)
    ):
        return None
    left, top, right, bottom = bounds
    height, width = frame_bgr.shape[:2]
    if (
        left < 0
        or top < 0
        or right > width
        or bottom > height
        or right - left < 2
        or bottom - top < 2
    ):
        return None
    crop_bgr = frame_bgr[top:bottom, left:right]
    if crop_bgr.size == 0:
        return None
    return cv2.cvtColor(crop_bgr.copy(), cv2.COLOR_BGR2RGB)


def extract_face_crop_rgb(frame_bgr, landmarks):
    """Return an owned RGB crop around one validated face, or None if unusable."""
    if not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3:
        return None
    bounds = face_crop_bounds(landmarks, frame_bgr.shape[1], frame_bgr.shape[0])
    return extract_face_crop_rgb_from_bounds(frame_bgr, bounds) if bounds else None


def extract_hand_landmarks(frame_bgr):
    """Return up to two hands as lists of normalized Point landmarks."""
    if frame_bgr is None:
        return []

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    with _hands_lock:
        results = _hands.process(rgb)
    if not results.multi_hand_landmarks:
        return []
    return [
        [Point(lm.x, lm.y, lm.z) for lm in hand.landmark]
        for hand in results.multi_hand_landmarks
    ]


def occlusion_frame_quality(frame_bgr):
    """Reject clearly unusable lighting before evaluating hand/face overlap."""
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        return False
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    mean_luminance = float(np.mean(gray))
    luminance_spread = float(np.std(gray))
    return (
        np.isfinite(mean_luminance)
        and np.isfinite(luminance_spread)
        and 20.0 <= mean_luminance <= 238.0
        and luminance_spread >= 5.0
    )


def validate_prompt(prompt_key, landmarks_sequence, timestamps=None):
    """Check whether the facial action(s) named by prompt_key were actually
    performed across landmarks_sequence (one frame's Point list per entry,
    as returned by extract_landmarks() above).

    Delegates to the real engine (validators.livenessEngine.LivenessEngine):
    smile is judged by a face-width-normalized mouth-width ratio relative
    to a neutral baseline (not a flat mouth-aspect-ratio threshold), blink
    requires a full open->closed->open cycle, time-based prompts (hold/
    continuous/slow) use the supplied capture timestamps, and expression
    checks (smile/eyebrows/mouth) are only judged on roughly frontal frames.
    See validators/ for the implementation.
    """
    with _liveness_engine_lock:
        return _liveness_engine.validate_prompt(
            prompt_key, landmarks_sequence, timestamps
        )


# ════════════════════════════════════════════════════════════════════════════
# Gaze-following ("look at the dot") liveness check — unchanged by the
# Section 2 work above. This was already real (not a stub) and already
# tested; extract_landmarks() now returning real 478-point Point lists
# (instead of the old 468-point stub) means the length guard below stops
# short-circuiting to neutral (0, 0) on real frames — no code change here
# was needed for that to start working.
#
# MediaPipe Face Mesh landmark indices used (with refine_landmarks=True,
# 478 total landmarks; indices 468-477 are the iris points):
#   Right eye (image-left)  corners: 33  (outer), 133 (inner)
#   Right eye (image-left)  lids:    159 (top),   145 (bottom)
#   Right eye iris:                  468 (center), 469-472 (contour)
#   Left eye  (image-right) corners: 263 (outer), 362 (inner)
#   Left eye  (image-right) lids:    386 (top),   374 (bottom)
#   Left eye  iris:                  473 (center), 474-477 (contour)
# ════════════════════════════════════════════════════════════════════════════

_TOTAL_LANDMARKS_WITH_IRIS = 478

RIGHT_EYE_OUTER = 33
RIGHT_EYE_INNER = 133
RIGHT_EYE_TOP = 159
RIGHT_EYE_BOTTOM = 145
RIGHT_EYE_IRIS = (468, 469, 470, 471, 472)

LEFT_EYE_OUTER = 263
LEFT_EYE_INNER = 362
LEFT_EYE_TOP = 386
LEFT_EYE_BOTTOM = 374
LEFT_EYE_IRIS = (473, 474, 475, 476, 477)

# Minimum baseline-relative gaze displacement, in the target's direction,
# required before an axis counts as "moved toward the target". THIS is the
# real calibration knob for the gaze check — not `tolerance` below. Real
# eye movement (measured from live captures) only ever displaces the
# estimate_gaze() output by roughly 0.1-0.3 for even a full corner-to-corner
# look, so grading against a target's raw ±1.0 coordinate (the old
# behavior) could never be satisfied — the eyes physically can't move the
# iris that far relative to the eye-corner landmarks. GAZE_MOVEMENT_MIN_*
# instead asks "did you move a believable amount in the right direction
# from where you started", which sits comfortably below the measured real
# range while still rejecting a fixed stare or camera noise. Tune these
# against real measured gaze magnitudes, not the target scale.
#
# Split per axis because the two axes are NOT physically comparable:
# horizontal iris travel is roughly bounded by the eye-corner-to-corner
# span, but vertical travel is additionally choked by the eyelids
# occluding the iris before it can move as far — measured live, looking
# left/right swings dx ~0.11-0.14, but looking up only swings dy ~0.02-0.05.
# A single shared minimum tuned to the horizontal range (0.06) made every
# straight-up target fail despite genuine movement, so each axis gets its
# own threshold instead of forcing one number to fit both ranges.
def _positive_float_env(name, default):
    try:
        value = float(os.getenv(name, str(default)))
    except ValueError:
        raise RuntimeError(f"{name} must be a number") from None
    if not math.isfinite(value) or value <= 0:
        raise RuntimeError(f"{name} must be a positive number")
    return value


def _positive_int_env(name, default):
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        raise RuntimeError(f"{name} must be an integer") from None
    if value < 1:
        raise RuntimeError(f"{name} must be a positive integer")
    return value


GAZE_MOVEMENT_MIN_X = _positive_float_env("GAZE_MOVEMENT_MIN_X", 0.04)
GAZE_MOVEMENT_MIN_Y = _positive_float_env("GAZE_MOVEMENT_MIN_Y", 0.03)
GAZE_OFF_AXIS_MAX_DRIFT = _positive_float_env("GAZE_OFF_AXIS_MAX_DRIFT", 0.35)

# A target coordinate at/near 0 (GAZE_TARGET_POOL values are exactly one of
# -1.0/0.0/1.0) doesn't call for movement on that axis at all — e.g. a
# pure-left target only cares about x. 0.5 cleanly separates "axis is -1/1"
# from "axis is 0" for that exact value set.
GAZE_TARGET_AXIS_EPS = _positive_float_env("GAZE_TARGET_AXIS_EPS", 0.5)

# How many of the leading frames establish the "neutral" baseline gaze.
GAZE_BASELINE_FRAMES = _positive_int_env("GAZE_BASELINE_FRAMES", 3)

# A frame whose gaze is further than this (on either axis) from the median
# gaze of the whole capture is a tracking spike, not eye movement: genuine
# movement stays within ~0.2 of the median (live: two frames at y=-0.52 and
# -0.75 dragged a mean baseline far enough to fail a genuine attempt with
# dx=0.02). Such frames are left out of the baseline AND the movement peaks.
GAZE_OUTLIER_MAX_DEVIATION = _positive_float_env("GAZE_OUTLIER_MAX_DEVIATION", 0.3)

# Need at least this many usable (landmarked, eyes open) frames to evaluate.
MIN_FRAMES_FOR_GAZE_CHECK = _positive_int_env("MIN_FRAMES_FOR_GAZE_CHECK", 3)

# With a timed capture (the client shows a centre fixation dot first, see
# gaze_check_detail), at least this many open-eye frames from before the
# target appeared must make up the baseline.
GAZE_MIN_BASELINE_FRAMES = _positive_int_env("GAZE_MIN_BASELINE_FRAMES", 2)

# Reaction timing (timed captures only). Eyes cannot start toward a target
# sooner than ~120 ms after it appears (human saccade latency is ~150-250
# ms, and a frame's timestamp is when the client drew it, after camera
# latency, so measured latency only reads longer). An attempt whose eye
# movement starts earlier was not a reaction to the dot: it fails as
# reaction_too_fast. Onset is the first post-target frame whose displacement
# along the judged axis reaches GAZE_REACTION_ONSET_FRACTION of that
# attempt's own peak displacement. Relative to the peak, baseline noise
# (live: +-0.01 around target onset, which a fixed 0.02 cut read as the
# start, 6 ms after the target) does not count as the start of the move.
GAZE_MIN_REACTION_MS = _positive_float_env("GAZE_MIN_REACTION_MS", 120.0)
GAZE_REACTION_ONSET_FRACTION = _positive_float_env("GAZE_REACTION_ONSET_FRACTION", 0.5)
# The other end of the reaction window: eyes that only start toward the dot
# more than this long after it appeared were not reacting to it (a replayed
# or delayed video that drifts into the right side late, or a user who looked
# around until they found it). Such an attempt fails as reaction_too_slow.
# The client shows the target for 2 s; a live reaction is ~150-400 ms plus
# camera latency.
GAZE_MAX_REACTION_MS = _positive_float_env("GAZE_MAX_REACTION_MS", 1000.0)
if GAZE_MAX_REACTION_MS <= GAZE_MIN_REACTION_MS:
    raise RuntimeError("GAZE_MAX_REACTION_MS must be greater than GAZE_MIN_REACTION_MS")

# A face turned further than this (median |yaw| proxy over the capture,
# landmarkUtils.getYaw units) cannot be judged: iris-in-eye position is
# eye-in-head, and a turned head changes it without any gaze change. Such
# an attempt is not counted (the user is asked to face the camera). Live
# neutral frames sit at |yaw| <= 0.05. Known limit: smaller head movements
# are not compensated.
GAZE_MAX_ABS_YAW = _positive_float_env("GAZE_MAX_ABS_YAW", 0.2)

# Width / height of a gaze capture when the caller does not know it (the
# gaze client asks for 640x480). Normalized landmark x is a fraction of the
# width and y of the height; distances across both axes need the aspect.
DEFAULT_FRAME_ASPECT = 4.0 / 3.0

# An eye is closed when its lid gap is below this fraction of its own width
# (corner to corner), both in pixel units. Scale-free: the same eye reads
# the same at any distance from the camera. The old absolute gap
# (normalized y, threshold ~0.025 effective) called normal open eyes closed
# (live open gaps 0.025-0.037 at 480 px = 12-18 px). For a face filling a
# typical webcam frame an eye is ~38-55 px wide, so those open eyes read
# ~0.22-0.46 here, while a blink (lids within 2-4 px) reads under ~0.10.
GAZE_CLOSED_EYE_RATIO = _positive_float_env("GAZE_CLOSED_EYE_RATIO", 0.14)

# A blink can make the iris landmarks jump to the eye corners, clamping
# estimate_gaze() x to +-1.0; real eye movement never gets near that
# (measured |dx| <= ~0.14). A clamped x also marks a closed-eye frame.
GAZE_CLOSED_EYE_SENTINEL = 0.999


def _scaled(point, aspect):
    """(x, y) with x rescaled to height units, so both axes are in the same
    (pixel-proportional) unit."""
    return point[0] * aspect, point[1]


def _eye_metrics(landmarks, iris_idxs, outer_idx, inner_idx, top_idx, bottom_idx, aspect):
    """(gx, gy, openness) for one eye.

    gx: iris position between the eye corners, -1 (image-left corner) to
    +1 (image-right corner). A ratio along x only, so the frame aspect does
    not matter.

    gy: the iris centre's offset from the line through the two eye corners,
    along that line's normal (positive = image-down), divided by the eye's
    width. The corners are fixed to the skull, unlike the lids, which follow
    the eye up and down and cancelled most of the old lid-based measure.

    openness: lid gap / eye width, both in pixel units (GAZE_CLOSED_EYE_RATIO).
    """
    iris_pts = [_scaled(landmarks[i], aspect) for i in iris_idxs]
    iris_x = sum(p[0] for p in iris_pts) / len(iris_pts)
    iris_y = sum(p[1] for p in iris_pts) / len(iris_pts)

    first, second = _scaled(landmarks[outer_idx], aspect), _scaled(landmarks[inner_idx], aspect)
    left, right = (first, second) if first[0] <= second[0] else (second, first)
    width = math.hypot(right[0] - left[0], right[1] - left[1])
    if width < 1e-9:
        return 0.0, 0.0, 0.0

    gx = ((iris_x - left[0]) / (right[0] - left[0]) - 0.5) * 2.0 if right[0] - left[0] > 1e-9 else 0.0

    unit_x, unit_y = (right[0] - left[0]) / width, (right[1] - left[1]) / width
    normal_x, normal_y = -unit_y, unit_x          # (0, 1) for a level eye: image-down
    mid_x, mid_y = (left[0] + right[0]) / 2.0, (left[1] + right[1]) / 2.0
    gy = ((iris_x - mid_x) * normal_x + (iris_y - mid_y) * normal_y) / width

    top, bottom = _scaled(landmarks[top_idx], aspect), _scaled(landmarks[bottom_idx], aspect)
    openness = math.hypot(top[0] - bottom[0], top[1] - bottom[1]) / width
    return gx, gy, openness


def _both_eyes(landmarks, aspect):
    right = _eye_metrics(
        landmarks, RIGHT_EYE_IRIS, RIGHT_EYE_OUTER, RIGHT_EYE_INNER,
        RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM, aspect,
    )
    left = _eye_metrics(
        landmarks, LEFT_EYE_IRIS, LEFT_EYE_OUTER, LEFT_EYE_INNER,
        LEFT_EYE_TOP, LEFT_EYE_BOTTOM, aspect,
    )
    return right, left


def estimate_gaze(landmarks, frame_aspect=None):
    """Return (gaze_x, gaze_y), averaged over both eyes and clamped to
    [-1, 1]: -1 = looking left/up, +1 = looking right/down, 0 = centre.

    gaze_x is the iris position between the eye corners (about +-0.1-0.3 for
    genuine eye movement); gaze_y is the iris offset from the eye-corner
    line in eye widths (see _eye_metrics). Coordinates are in the RAW
    (unmirrored) captured-frame space, the space extract_landmarks() returns.
    frame_aspect is the capture's width / height (DEFAULT_FRAME_ASPECT when
    unknown); it only affects gaze_y.
    """
    if landmarks is None or len(landmarks) < _TOTAL_LANDMARKS_WITH_IRIS:
        return (0.0, 0.0)
    aspect = frame_aspect or DEFAULT_FRAME_ASPECT
    (right_gx, right_gy, _), (left_gx, left_gy, _) = _both_eyes(landmarks, aspect)
    gaze_x = max(-1.0, min(1.0, (right_gx + left_gx) / 2.0))
    gaze_y = max(-1.0, min(1.0, (right_gy + left_gy) / 2.0))
    return (gaze_x, gaze_y)


def eye_openness(landmarks, frame_aspect=None):
    """Mean lid gap / eye width of both eyes (GAZE_CLOSED_EYE_RATIO), or
    None without iris-refined landmarks."""
    if landmarks is None or len(landmarks) < _TOTAL_LANDMARKS_WITH_IRIS:
        return None
    (_, _, right), (_, _, left) = _both_eyes(landmarks, frame_aspect or DEFAULT_FRAME_ASPECT)
    return (right + left) / 2.0


def eye_lid_gap(landmarks):
    """Mean raw vertical lid gap (normalized y) of both eyes: the old,
    distance-dependent closed-eye signal, kept for debug logs only."""
    return (
        abs(landmarks[RIGHT_EYE_TOP][1] - landmarks[RIGHT_EYE_BOTTOM][1])
        + abs(landmarks[LEFT_EYE_TOP][1] - landmarks[LEFT_EYE_BOTTOM][1])
    ) / 2.0


def is_closed_eye_gaze(landmarks, gaze=None, frame_aspect=None):
    """True for a frame whose eyes are closed (a blink): lid gap under
    GAZE_CLOSED_EYE_RATIO of the eye's width, or an iris clamped to a
    corner. Landmarks without the iris points cannot be judged and are
    never called closed."""
    if landmarks is None or len(landmarks) < _TOTAL_LANDMARKS_WITH_IRIS:
        return False
    gaze_x, _gaze_y = gaze if gaze is not None else estimate_gaze(landmarks, frame_aspect)
    return (
        abs(gaze_x) >= GAZE_CLOSED_EYE_SENTINEL
        or eye_openness(landmarks, frame_aspect) < GAZE_CLOSED_EYE_RATIO
    )


def _peak_axis_displacement(baseline_val, values, sign):
    """Largest baseline-relative displacement across `values`, signed so a
    move in the direction `sign` (+1/-1) reads positive. A frame that only
    ever moves the *wrong* way yields a negative peak (never crosses zero).
    """
    if sign == 0 or not values:
        return 0.0
    return max((v - baseline_val) * sign for v in values)


def _peak_axis_drift(baseline_val, values):
    """Largest absolute baseline-relative displacement, direction-agnostic
    — used for axes the target doesn't call for, purely to cap drift."""
    if not values:
        return 0.0
    return max(abs(v - baseline_val) for v in values)


def _median(values):
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def _gaze_outlier_keep_mask(gazes, max_deviation=None):
    """One bool per gaze: False for a frame further than max_deviation on
    either axis from the per-axis median of `gazes`."""
    if max_deviation is None:
        max_deviation = GAZE_OUTLIER_MAX_DEVIATION
    if not gazes:
        return []
    median_x = _median([gaze[0] for gaze in gazes])
    median_y = _median([gaze[1] for gaze in gazes])
    return [
        abs(gaze[0] - median_x) <= max_deviation
        and abs(gaze[1] - median_y) <= max_deviation
        for gaze in gazes
    ]


def drop_gaze_outliers(gazes, max_deviation=None):
    """(kept gazes, outlier count): frames further than max_deviation on
    either axis from the per-axis median of `gazes` are dropped."""
    keep = _gaze_outlier_keep_mask(gazes, max_deviation)
    kept = [gaze for gaze, ok in zip(gazes, keep) if ok]
    return kept, len(gazes) - len(kept)


def _median_abs_yaw(landmarks_sequence):
    yaws = [
        abs(pose[0])
        for pose in (head_pose_proxies(lm) for lm in landmarks_sequence if lm is not None)
        if pose is not None
    ]
    return _median(yaws) if yaws else None


def gaze_check_detail(
    landmarks_sequence, target_x, target_y, tolerance=GAZE_OFF_AXIS_MAX_DRIFT,
    timestamps=None, target_shown_at=None, frame_aspect=None,
):
    """Whether the eyes moved toward the target from where they started,
    with every number behind the decision (callers log it).

    Grades DIRECTION + RELATIVE MOVEMENT from a baseline, never distance to
    the target's raw +-1 coordinate (genuine eye movement swings
    estimate_gaze() only ~0.1-0.3). For each axis the target calls for (sign
    of target_x / target_y; GAZE_TARGET_POOL values are exactly -1/0/1) the
    peak baseline-relative displacement in that direction must reach that
    axis's minimum (GAZE_MOVEMENT_MIN_X / _Y). An axis the target does not
    call for needs no movement but its drift is capped by `tolerance`. A
    fixed stare fails: it never moves from its own baseline.

    Vertical movement depends on gaze_config.GAZE_VERTICAL_MODE:
    - off: every target is judged on x alone; a target needing no x
      movement (the centre, straight up/down) fails as unsupported_target.
    - shadow: the same x judging; a straight up/down target always passes
      (reason shadow_vertical_only). The centre is still unsupported.
    - on: both axes; a target's vertical part needs GAZE_MOVEMENT_MIN_Y
      toward it, and a target with no vertical part caps y drift.
    In every mode the vertical measure is returned for logs: dy (peak
    toward the target's vertical side, or drift), dy_signed (median of the
    judged frames minus the baseline, positive = image-down), dy_peak_up and
    dy_peak_down.

    Reaction timing (timed capture only): reaction_ms is when the eyes
    started toward the target, in ms after it appeared, measured on x when
    the target has a horizontal part, else on y. An attempt that would pass
    fails as reaction_too_fast when reaction_ms < GAZE_MIN_REACTION_MS and
    as reaction_too_slow when reaction_ms > GAZE_MAX_REACTION_MS (never a
    shadow_vertical_only pass, which is not judged).

    Baseline:
    - Timed capture (timestamps aligned with landmarks_sequence, and the
      client's target_shown_at on the same clock): the baseline is every
      open-eye frame captured BEFORE the target appeared (the client shows
      a centre fixation dot then), and only frames from then on are judged.
      Outliers are judged within each phase, against that phase's median.
    - Otherwise (legacy client): the first GAZE_BASELINE_FRAMES open-eye
      frames, outliers judged against the whole capture's median.

    A face turned beyond GAZE_MAX_ABS_YAW fails as face_not_frontal with
    counted=False: the caller must not count the attempt.

    Closed-eye frames (is_closed_eye_gaze) are dropped before anything
    else. Returns a dict: passed, counted, reason, baseline (x, y) or None,
    dx, dy, x_required, y_required, closed_eye_frames, outlier_frames,
    baseline_source, median_abs_yaw and the thresholds used.
    """
    aspect = frame_aspect or DEFAULT_FRAME_ASPECT
    timed = (
        timestamps is not None
        and target_shown_at is not None
        and len(timestamps) == len(landmarks_sequence)
    )
    gazes, phases, elapsed = [], [], []
    closed_eye_frames = 0
    openness = []
    for position, landmarks in enumerate(landmarks_sequence):
        if landmarks is None:
            continue
        ratio = eye_openness(landmarks, aspect)
        if ratio is not None:
            openness.append(ratio)
        gaze = estimate_gaze(landmarks, aspect)
        if is_closed_eye_gaze(landmarks, gaze, aspect):
            closed_eye_frames += 1
            continue
        gazes.append(gaze)
        phases.append(
            ("baseline" if timestamps[position] < target_shown_at else "target")
            if timed else None
        )
        elapsed.append(timestamps[position] - target_shown_at if timed else None)

    median_yaw = _median_abs_yaw(landmarks_sequence)
    if median_yaw is not None and median_yaw > GAZE_MAX_ABS_YAW:
        detail = _gaze_result(
            False, "face_not_frontal", None, None, None, None, None, tolerance,
            0, "pre_target" if timed else "leading_frames",
        )
        detail["counted"] = False
    else:
        detail = _gaze_check_from_gazes(
            gazes, target_x, target_y, tolerance,
            phases=phases if timed else None,
            elapsed=elapsed if timed else None,
        )
        if detail["reason"] == "insufficient_frames" and closed_eye_frames:
            detail["reason"] = "insufficient_open_eye_frames"
    detail["target"] = (target_x, target_y)
    detail["closed_eye_frames"] = closed_eye_frames
    detail["closed_eye_ratio"] = GAZE_CLOSED_EYE_RATIO
    # Lid gap / eye width over every landmarked frame (closed ones too), so
    # logs show where real open and closed eyes sit against the threshold.
    detail["eye_openness_min"] = min(openness) if openness else None
    detail["eye_openness_median"] = _median(openness) if openness else None
    detail["eye_openness_max"] = max(openness) if openness else None
    detail["median_abs_yaw"] = median_yaw
    detail["max_abs_yaw"] = GAZE_MAX_ABS_YAW
    detail["frame_aspect"] = aspect
    return detail


def _gaze_result(passed, reason, baseline, dx, dy, x_required, y_required,
                 tolerance, outlier_frames, baseline_source, **measured):
    """measured: dy_signed, dy_peak_up, dy_peak_down, reaction_ms,
    reaction_axis, baseline_frame_count, target_frame_count (None when not
    reached)."""
    result = {
        "passed": passed,
        "counted": True,
        "reason": reason,
        "baseline": baseline,
        "dx": dx,
        "dy": dy,
        "x_required": x_required,
        "y_required": y_required,
        "x_threshold": GAZE_MOVEMENT_MIN_X,
        "y_threshold": GAZE_MOVEMENT_MIN_Y,
        "off_axis_tolerance": tolerance,
        "axis_epsilon": GAZE_TARGET_AXIS_EPS,
        "baseline_frames": GAZE_BASELINE_FRAMES,
        "minimum_frames": MIN_FRAMES_FOR_GAZE_CHECK,
        "outlier_frames": outlier_frames,
        "outlier_max_deviation": GAZE_OUTLIER_MAX_DEVIATION,
        "baseline_source": baseline_source,
        "vertical_mode": GAZE_VERTICAL_MODE,
        "min_reaction_ms": GAZE_MIN_REACTION_MS,
        "max_reaction_ms": GAZE_MAX_REACTION_MS,
        "dy_signed": None,
        "dy_peak_up": None,
        "dy_peak_down": None,
        "reaction_ms": None,
        "reaction_axis": None,
        "baseline_frame_count": None,
        "target_frame_count": None,
    }
    result.update(measured)
    return result


def gaze_reaction_onset(values, elapsed, baseline_val, sign, fraction=None):
    """Milliseconds after the target appeared at which the eyes started
    toward it on one axis, or None (no movement toward it, or no timing).

    `values` are the post-target frames in order. The start is the first of
    them displaced toward the target (`sign`) by at least `fraction`
    (GAZE_REACTION_ONSET_FRACTION) of the largest such displacement."""
    if fraction is None:
        fraction = GAZE_REACTION_ONSET_FRACTION
    if not values or elapsed is None or len(elapsed) != len(values):
        return None
    displacement = [(value - baseline_val) * sign for value in values]
    peak = max(displacement)
    if peak <= 0:
        return None
    onset = next(
        position for position, value in enumerate(displacement)
        if value >= fraction * peak
    )
    return elapsed[onset]


def _gaze_check_from_gazes(gazes, target_x, target_y, tolerance, phases=None,
                           elapsed=None):
    """gaze_check_detail() on open-eye (gaze_x, gaze_y) estimates.

    phases: None (legacy: the first GAZE_BASELINE_FRAMES frames are the
    baseline) or one "baseline"/"target" label per gaze (timed capture).
    elapsed: with phases, one value per gaze: ms since the target appeared."""
    gazes = list(gazes)
    evaluation_elapsed = None
    if phases is None:
        source = "leading_frames"
        gazes, outlier_frames = drop_gaze_outliers(gazes)
        if len(gazes) < MIN_FRAMES_FOR_GAZE_CHECK:
            return _gaze_result(False, "insufficient_frames", None, None, None,
                                None, None, tolerance, outlier_frames, source)
        baseline_n = min(GAZE_BASELINE_FRAMES, len(gazes))
        baseline_gazes = gazes[:baseline_n]
        evaluation_gazes = gazes[baseline_n:] or gazes
    else:
        source = "pre_target"
        if elapsed is None or len(elapsed) != len(gazes):
            elapsed = [None] * len(gazes)
        baseline_gazes, baseline_outliers = drop_gaze_outliers(
            [g for g, phase in zip(gazes, phases) if phase == "baseline"]
        )
        target = [(g, t) for g, phase, t in zip(gazes, phases, elapsed) if phase == "target"]
        keep = _gaze_outlier_keep_mask([g for g, _t in target])
        evaluation_gazes = [g for (g, _t), ok in zip(target, keep) if ok]
        evaluation_elapsed = [t for (_g, t), ok in zip(target, keep) if ok]
        if any(t is None for t in evaluation_elapsed):
            evaluation_elapsed = None
        outlier_frames = baseline_outliers + len(target) - len(evaluation_gazes)
        counts = {
            "baseline_frame_count": len(baseline_gazes),
            "target_frame_count": len(evaluation_gazes),
        }
        if len(baseline_gazes) < GAZE_MIN_BASELINE_FRAMES:
            return _gaze_result(False, "insufficient_baseline_frames", None, None, None,
                                None, None, tolerance, outlier_frames, source, **counts)
        if len(evaluation_gazes) < MIN_FRAMES_FOR_GAZE_CHECK:
            return _gaze_result(False, "insufficient_frames", None, None, None,
                                None, None, tolerance, outlier_frames, source, **counts)

    baseline_x = _median([g[0] for g in baseline_gazes])
    baseline_y = _median([g[1] for g in baseline_gazes])
    baseline = (baseline_x, baseline_y)
    gx_values = [gx for gx, _ in evaluation_gazes]
    gy_values = [gy for _, gy in evaluation_gazes]

    # The vertical measure, logged in every mode (positive = image-down).
    measured = {
        "dy_signed": _median(gy_values) - baseline_y,
        "dy_peak_down": _peak_axis_displacement(baseline_y, gy_values, 1.0),
        "dy_peak_up": _peak_axis_displacement(baseline_y, gy_values, -1.0),
        "baseline_frame_count": len(baseline_gazes),
        "target_frame_count": len(evaluation_gazes),
    }

    mode = GAZE_VERTICAL_MODE
    x_required = abs(target_x) > GAZE_TARGET_AXIS_EPS
    has_y = abs(target_y) > GAZE_TARGET_AXIS_EPS
    y_required = mode == "on" and has_y
    x_sign = 1.0 if target_x > 0 else -1.0
    y_sign = 1.0 if target_y > 0 else -1.0

    # Reaction on x when the target has a horizontal part (the reliable
    # axis), else on y.
    if x_required:
        measured["reaction_axis"] = "x"
        measured["reaction_ms"] = gaze_reaction_onset(
            gx_values, evaluation_elapsed, baseline_x, x_sign,
        )
    elif has_y:
        measured["reaction_axis"] = "y"
        measured["reaction_ms"] = gaze_reaction_onset(
            gy_values, evaluation_elapsed, baseline_y, y_sign,
        )

    if not x_required and (not has_y or mode == "off"):
        return _gaze_result(False, "unsupported_target", baseline, None, None,
                            False, False, tolerance, outlier_frames, source, **measured)

    if x_required:
        dx = _peak_axis_displacement(baseline_x, gx_values, x_sign)
        x_ok = dx >= GAZE_MOVEMENT_MIN_X
    else:
        dx = _peak_axis_drift(baseline_x, gx_values)
        x_ok = dx <= tolerance

    if has_y:
        dy = _peak_axis_displacement(baseline_y, gy_values, y_sign)
    else:
        dy = _peak_axis_drift(baseline_y, gy_values)

    if not x_required and mode == "shadow":
        # Straight up/down in shadow: shown to collect measurements, not judged.
        return _gaze_result(True, "shadow_vertical_only", baseline, dx, dy,
                            False, False, tolerance, outlier_frames, source, **measured)

    if y_required:
        y_ok = dy >= GAZE_MOVEMENT_MIN_Y
    elif mode == "on":
        y_ok = dy <= tolerance
    else:
        y_ok = True                       # vertical not judged

    reaction_ms = measured["reaction_ms"]
    too_fast = reaction_ms is not None and reaction_ms < GAZE_MIN_REACTION_MS
    too_slow = reaction_ms is not None and reaction_ms > GAZE_MAX_REACTION_MS
    passed = x_ok and y_ok and not too_fast and not too_slow
    reason = (
        "pass" if passed
        else "no_x_movement" if not x_ok
        else "no_y_movement" if not y_ok
        else "reaction_too_fast" if too_fast
        else "reaction_too_slow"
    )
    return _gaze_result(passed, reason, baseline, dx, dy, x_required, y_required,
                        tolerance, outlier_frames, source, **measured)


def check_gaze_at_target(
    landmarks_sequence, target_x, target_y,
    tolerance=GAZE_OFF_AXIS_MAX_DRIFT, **timing,
):
    """Given frames captured while a dot was shown at normalized position
    (target_x, target_y) in [-1,1], return True if the gaze moved the right
    way from its own neutral baseline. See gaze_check_detail() for the full
    reasoning and diagnostic detail this delegates to."""
    return gaze_check_detail(
        landmarks_sequence, target_x, target_y, tolerance, **timing,
    )["passed"]


# ── Face box from Face Mesh landmarks (for dlib known_face_locations) ───────

# Consecutive single-face frames whose face box jumps by more than either
# limit may be a different face swapped in; dlib checks both sides.
FACE_JUMP_MAX_CENTRE_SHIFT = 0.25   # x the previous box's width
FACE_JUMP_MAX_AREA_CHANGE = 0.40    # x the previous box's area


def face_box(landmarks, width, height):
    """Pixel (top, right, bottom, left) box around normalized landmarks,
    clamped to the image; dlib's known_face_locations order. None when the
    landmarks are missing or the box is empty."""
    if not landmarks or width <= 0 or height <= 0:
        return None
    xs = [point.x for point in landmarks]
    ys = [point.y for point in landmarks]
    left = max(0, int(math.floor(min(xs) * width)))
    right = min(width, int(math.ceil(max(xs) * width)))
    top = max(0, int(math.floor(min(ys) * height)))
    bottom = min(height, int(math.ceil(max(ys) * height)))
    if right - left < 2 or bottom - top < 2:
        return None
    return top, right, bottom, left


# Identity samples (dlib) are only taken from near-frontal frames: a face
# at extreme yaw encodes far from the same person's frontal template (live:
# a genuine user's nod_turn_left reached yaw -1.05, the forced samples there
# read as a different face and killed the session). Units are
# landmarkUtils.getYaw/getPitch proxies. Live neutral frames sit at
# |yaw| <= 0.05 and pitch 0.10-0.19 (the pitch proxy is not centred on 0);
# turn actions pass at |yaw| > 0.08 and peak 0.40-1.05, nods peak ~0.31.
IDENTITY_MAX_ABS_YAW = _positive_float_env("IDENTITY_MAX_ABS_YAW", 0.25)
IDENTITY_MAX_ABS_PITCH = _positive_float_env("IDENTITY_MAX_ABS_PITCH", 0.30)
_POSE_LANDMARKS = (1, 10, 152, 234, 454)


def head_pose_proxies(landmarks):
    """(yaw, pitch) proxies of one face, or None when not computable."""
    if not landmarks or len(landmarks) <= max(_POSE_LANDMARKS):
        return None
    try:
        return float(landmarkUtils.getYaw(landmarks)), float(landmarkUtils.getPitch(landmarks))
    except (AttributeError, IndexError, TypeError, ValueError, ZeroDivisionError):
        return None


def is_identity_frontal(landmarks):
    """Whether a frame's face is frontal enough to be an identity sample.
    No landmarks: False. Pose not computable (a partial landmark list, never
    real MediaPipe output, which always has 478 points): True."""
    if not landmarks:
        return False
    pose = head_pose_proxies(landmarks)
    if pose is None:
        return True
    yaw, pitch = pose
    return abs(yaw) <= IDENTITY_MAX_ABS_YAW and abs(pitch) <= IDENTITY_MAX_ABS_PITCH


def face_box_jumps(boxes):
    """Positions (i, j) of consecutive boxed frames (frames with no box are
    skipped) whose box centre moved more than FACE_JUMP_MAX_CENTRE_SHIFT of
    the earlier width, or whose area changed by more than
    FACE_JUMP_MAX_AREA_CHANGE of the earlier area."""
    jumps = []
    previous = None
    for position, box in enumerate(boxes):
        if box is None:
            continue
        if previous is not None:
            before_position, before = previous
            top0, right0, bottom0, left0 = before
            top1, right1, bottom1, left1 = box
            width0 = right0 - left0
            area0 = width0 * (bottom0 - top0)
            area1 = (right1 - left1) * (bottom1 - top1)
            shift = math.hypot(
                (left1 + right1 - left0 - right0) / 2,
                (top1 + bottom1 - top0 - bottom0) / 2,
            )
            if (
                shift > FACE_JUMP_MAX_CENTRE_SHIFT * width0
                or abs(area1 - area0) > FACE_JUMP_MAX_AREA_CHANGE * area0
            ):
                jumps.append((before_position, position))
        previous = (position, box)
    return jumps
