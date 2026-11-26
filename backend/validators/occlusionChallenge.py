"""Server-side, frame-sequence validation for live hand/face occlusion prompts."""

import math


OCCLUSION_PROMPTS = {
    "cover_left_eye": "Cover your LEFT eye with your hand.",
    "cover_right_eye": "Cover your RIGHT eye with your hand.",
    "cover_mouth": "Cover your mouth with your hand.",
    "cover_nose_mouth": "Cover your nose and mouth with your hand.",
    "move_hand_left_to_right": "Move your hand slowly across your face from left to right.",
    "move_hand_right_to_left": "Move your hand slowly across your face from right to left.",
}

_REGION_LANDMARKS = {
    "cover_left_eye": (263, 362, 386, 374, 385, 387, 380, 373, 390, 249),
    "cover_right_eye": (33, 133, 159, 145, 158, 153, 154, 144, 163, 7),
    "cover_mouth": (61, 291, 13, 14, 78, 308, 0, 17, 81, 311, 402, 178),
    "cover_nose_mouth": (
        1, 2, 98, 327, 168, 6, 197, 195, 5, 4, 94, 331,
        61, 291, 13, 14, 78, 308, 0, 17,
    ),
}

_FACE_BOUNDS_LANDMARKS = (10, 152, 234, 454)
_MIN_FACE_WIDTH = 0.12
_MIN_FACE_HEIGHT = 0.15
_MAX_FACE_SHIFT = 0.18
_MIN_OCCLUSION_OVERLAP = 0.30


def _xy(point):
    try:
        x = float(point.x)
        y = float(point.y)
    except AttributeError:
        try:
            x = float(point[0])
            y = float(point[1])
        except (TypeError, ValueError, IndexError, KeyError):
            return None
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(x) or not math.isfinite(y):
        return None
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        return None
    return x, y


def _bounds(points):
    coordinates = [_xy(point) for point in points]
    if not coordinates or any(point is None for point in coordinates):
        return None
    xs = [point[0] for point in coordinates]
    ys = [point[1] for point in coordinates]
    return min(xs), min(ys), max(xs), max(ys)


def _intersection_ratio(first, second):
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    if right <= left or bottom <= top:
        return 0.0
    area = (right - left) * (bottom - top)
    region_area = max(1e-9, (first[2] - first[0]) * (first[3] - first[1]))
    return area / region_area


def _padded(bounds, x_padding, y_padding):
    return (
        max(0.0, bounds[0] - x_padding),
        max(0.0, bounds[1] - y_padding),
        min(1.0, bounds[2] + x_padding),
        min(1.0, bounds[3] + y_padding),
    )


def _hand_bounds(hand):
    if not isinstance(hand, (list, tuple)) or len(hand) < 21:
        return None
    return _bounds(hand)


def _region_for_face(prompt, face_landmarks):
    indices = _REGION_LANDMARKS[prompt]
    if len(face_landmarks) <= max(indices):
        return None
    region = _bounds([face_landmarks[index] for index in indices])
    if region is None:
        return None
    padding = 0.035 if "eye" in prompt else 0.045
    return _padded(region, padding, padding)


def _hand_overlaps_region(hand, region):
    hand_box = _hand_bounds(hand)
    if hand_box is None:
        return False
    valid_points = [_xy(point) for point in hand]
    valid_points = [point for point in valid_points if point is not None]
    if len(valid_points) < 18:
        return False
    inside = sum(
        region[0] <= point[0] <= region[2]
        and region[1] <= point[1] <= region[3]
        for point in valid_points
    )
    return (
        inside >= 2
        and _intersection_ratio(region, hand_box) >= _MIN_OCCLUSION_OVERLAP
    )


class OcclusionChallengeEvaluator:
    """Accumulates one challenge's evidence without retaining camera frames."""

    def __init__(self, prompt, required_frames=3, release_frames=2):
        if prompt not in OCCLUSION_PROMPTS:
            raise ValueError("unsupported_occlusion_prompt")
        if type(required_frames) is not int or required_frames < 1:
            raise ValueError("required_frames_must_be_positive")
        if type(release_frames) is not int or release_frames < 1:
            raise ValueError("release_frames_must_be_positive")

        self.prompt = prompt
        self.required_frames = required_frames
        self.release_frames = release_frames
        self.valid_frames = 0
        self.invalid_frames = 0
        self.hand_seen = False
        self.initial_clear = False
        self.occlusion_frames = 0
        self.release_count = 0
        self.occlusion_reached = False
        self.passed = False
        self._face_reference = None
        self._move_start_x = None
        self._move_last_x = None
        self._move_samples = 0
        self._move_crossed = False

    def _face_bounds(self, face_landmarks):
        if not isinstance(face_landmarks, (list, tuple)) or len(face_landmarks) <= max(_FACE_BOUNDS_LANDMARKS):
            return None
        bounds = _bounds([face_landmarks[index] for index in _FACE_BOUNDS_LANDMARKS])
        if bounds is None:
            return None
        width = bounds[2] - bounds[0]
        height = bounds[3] - bounds[1]
        if width < _MIN_FACE_WIDTH or height < _MIN_FACE_HEIGHT:
            return None
        return bounds

    def _face_is_stable(self, bounds):
        center = ((bounds[0] + bounds[2]) / 2.0, (bounds[1] + bounds[3]) / 2.0)
        width = bounds[2] - bounds[0]
        if self._face_reference is None:
            self._face_reference = (center, width)
            return True
        old_center, old_width = self._face_reference
        if (
            math.hypot(center[0] - old_center[0], center[1] - old_center[1]) > _MAX_FACE_SHIFT
            or abs(width - old_width) / old_width > 0.45
        ):
            self._face_reference = (center, width)
            self.occlusion_frames = 0
            self.release_count = 0
            self.initial_clear = False
            return False
        return True

    def _movement_frame(self, hands, face_bounds):
        face_center = (face_bounds[0] + face_bounds[2]) / 2.0
        candidates = []
        for hand in hands:
            bounds = _hand_bounds(hand)
            if bounds is not None:
                candidates.append((bounds[0] + bounds[2]) / 2.0)
        if not candidates:
            self._move_last_x = None
            return "waiting_for_action"

        self.hand_seen = True
        hand_x = min(
            candidates,
            key=lambda value: abs(value - (self._move_last_x if self._move_last_x is not None else face_center)),
        )
        direction = 1 if self.prompt == "move_hand_left_to_right" else -1
        start_edge = face_bounds[0] - 0.02 if direction == 1 else face_bounds[2] + 0.02
        end_edge = face_bounds[2] + 0.02 if direction == 1 else face_bounds[0] - 0.02

        if self._move_start_x is None:
            if direction * (hand_x - start_edge) <= 0:
                self._move_start_x = hand_x
                self._move_last_x = hand_x
                self._move_samples = 1
            return "hand_detected"

        delta = hand_x - self._move_last_x
        if direction * delta < -0.04 or abs(delta) > 0.28:
            self._move_start_x = None
            self._move_last_x = hand_x
            self._move_samples = 0
            self._move_crossed = False
            return "hand_detected"

        self._move_samples += 1
        self._move_last_x = hand_x
        if direction * (hand_x - face_center) >= 0.04:
            self._move_crossed = True
        if (
            self._move_crossed
            and direction * (hand_x - end_edge) >= 0
            and self._move_samples >= self.required_frames + 1
        ):
            self.passed = True
            return "occlusion_verified"
        return "hand_detected"

    def process_frame(self, face_landmarks, hands_landmarks, quality_ok=True):
        """Process one decoded frame's landmarks and return a public status."""
        if self.passed:
            return {"status": "occlusion_verified", "reason_code": "challenge_passed"}
        if not quality_ok or not hands_landmarks and face_landmarks is None:
            self.invalid_frames += 1
            self.occlusion_frames = 0
            self.release_count = 0
            return {
                "status": "insufficient_camera_quality",
                "reason_code": "poor_frame_quality",
            }

        face_bounds = self._face_bounds(face_landmarks)
        if face_bounds is None or not self._face_is_stable(face_bounds):
            self.invalid_frames += 1
            self.occlusion_frames = 0
            self.release_count = 0
            return {
                "status": "insufficient_camera_quality",
                "reason_code": "face_quality_or_motion",
            }

        self.valid_frames += 1
        hands = [
            hand for hand in (hands_landmarks or [])
            if _hand_bounds(hand) is not None
        ]
        self.hand_seen = self.hand_seen or bool(hands)

        if self.prompt.startswith("move_hand_"):
            return {
                "status": self._movement_frame(hands, face_bounds),
                "reason_code": "hand_movement_in_progress",
            }

        region = _region_for_face(self.prompt, face_landmarks)
        if region is None:
            self.invalid_frames += 1
            return {
                "status": "insufficient_camera_quality",
                "reason_code": "face_landmarks_incomplete",
            }
        covered = any(_hand_overlaps_region(hand, region) for hand in hands)
        if covered:
            self.occlusion_frames += 1
            self.release_count = 0
            if self.initial_clear and self.occlusion_frames >= self.required_frames:
                self.occlusion_reached = True
            return {
                "status": "hand_detected",
                "reason_code": "target_region_occluded",
            }

        if not self.occlusion_reached:
            self.occlusion_frames = 0
            self.initial_clear = True
            return {
                "status": "hand_detected" if hands else "waiting_for_action",
                "reason_code": "waiting_for_target_occlusion",
            }

        self.release_count += 1
        if self.release_count >= self.release_frames:
            self.passed = True
            return {
                "status": "occlusion_verified",
                "reason_code": "target_occlusion_and_release_verified",
            }
        return {
            "status": "hand_detected",
            "reason_code": "waiting_for_hand_release",
        }

    def finish(self, timed_out=False):
        if self.passed:
            return {
                "status": "passed",
                "reason_code": "challenge_passed",
                "valid_frames": self.valid_frames,
            }
        if self.valid_frames < self.required_frames + self.release_frames:
            return {
                "status": "insufficient_camera_quality",
                "reason_code": "insufficient_valid_frames",
                "valid_frames": self.valid_frames,
            }
        return {
            "status": "failed",
            "reason_code": "challenge_timeout" if timed_out else "requested_action_not_verified",
            "valid_frames": self.valid_frames,
        }
