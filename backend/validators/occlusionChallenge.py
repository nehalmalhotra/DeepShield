"""Server-side, frame-sequence validation for live hand/face occlusion prompts."""

import math


# Instruction shown for each prompt. Every text is distinct, so a second
# attempt never repeats the wording of the first. None names a side: the
# evaluators accept either eye and either sweep direction (a mirrored
# self-view makes "left"/"right" ambiguous), so the words promise nothing
# the check does not verify.
OCCLUSION_PROMPTS = {
    "cover_left_eye": "Cover one of your eyes with your hand.",
    "cover_right_eye": "Place your palm over one eye, then lower it.",
    "cover_mouth": "Cover your mouth with your hand.",
    "cover_nose_mouth": "Cover your nose and mouth with your hand.",
    "move_hand_left_to_right": "Move your hand slowly across your face.",
    "move_hand_right_to_left": "Sweep your open hand past your face, then lower it.",
}

# Prompts that ask for the same action (they differ only in a side the
# evaluator does not check). A retry always moves to another group.
OCCLUSION_ACTION_GROUPS = {
    "cover_left_eye": "eye",
    "cover_right_eye": "eye",
    "cover_mouth": "mouth",
    "cover_nose_mouth": "nose_mouth",
    "move_hand_left_to_right": "hand_sweep",
    "move_hand_right_to_left": "hand_sweep",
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
# A hand partly outside the frame (wrist or fingers past the edge, common
# when a hand covers the mouth) still counts when at least this many of its
# 21 landmarks are inside; points up to _HAND_EDGE_MARGIN outside are
# clamped to the edge for its box.
_MIN_HAND_POINTS_IN_FRAME = 12
_HAND_EDGE_MARGIN = 0.35
# Face Mesh often loses a face that a hand covers. Such a frame still counts
# as covered when a hand overlaps the target region of the last clear face
# seen at most this many frames earlier (~1.5 s at the client's 10 fps).
_REFERENCE_MAX_AGE_FRAMES = 15
# Unjudgeable frames (poor quality, face lost with no covering hand) inside
# a cover or release run: up to this many in a row neither count nor reset
# the run.
_MAX_GAP_FRAMES = 2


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


def _hand_points(hand):
    """(points clamped to the frame, number inside the frame) for one hand,
    or (None, 0) when it is not a usable 21-point hand."""
    if not isinstance(hand, (list, tuple)) or len(hand) < 21:
        return None, 0
    points = []
    inside = 0
    for point in hand:
        try:
            x = float(point.x)
            y = float(point.y)
        except AttributeError:
            try:
                x = float(point[0])
                y = float(point[1])
            except (TypeError, ValueError, IndexError, KeyError):
                return None, 0
        except (TypeError, ValueError, OverflowError):
            return None, 0
        if not math.isfinite(x) or not math.isfinite(y):
            return None, 0
        if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
            inside += 1
        elif not (
            -_HAND_EDGE_MARGIN <= x <= 1.0 + _HAND_EDGE_MARGIN
            and -_HAND_EDGE_MARGIN <= y <= 1.0 + _HAND_EDGE_MARGIN
        ):
            continue
        points.append((min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)))
    if inside < _MIN_HAND_POINTS_IN_FRAME:
        return None, inside
    return points, inside


def _hand_bounds(hand):
    points, _inside = _hand_points(hand)
    if not points:
        return None
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return min(xs), min(ys), max(xs), max(ys)


def _region_for_face(prompt, face_landmarks):
    indices = _REGION_LANDMARKS[prompt]
    if len(face_landmarks) <= max(indices):
        return None
    region = _bounds([face_landmarks[index] for index in indices])
    if region is None:
        return None
    padding = 0.035 if "eye" in prompt else 0.045
    return _padded(region, padding, padding)


def _hand_region_overlap(hand, region):
    """Share of region covered by the hand's box (0.0 when the hand is not
    usable or fewer than 2 of its points are inside the region)."""
    points, _inside = _hand_points(hand)
    if not points:
        return 0.0
    inside = sum(
        region[0] <= point[0] <= region[2]
        and region[1] <= point[1] <= region[3]
        for point in points
    )
    if inside < 2:
        return 0.0
    return _intersection_ratio(region, _hand_bounds(hand))


def _hand_overlaps_region(hand, region):
    return _hand_region_overlap(hand, region) >= _MIN_OCCLUSION_OVERLAP


class EnrollmentOcclusionEvaluator:
    """Validate a clear-face, partial-occlusion, clear-face sequence."""

    def __init__(self, required_frames=3):
        if type(required_frames) is not int or required_frames < 1:
            raise ValueError("required_frames_must_be_positive")
        self.required_frames = required_frames

    def evaluate(self, face_landmarks_sequence, hands_sequence, face_counts):
        count = len(face_landmarks_sequence)
        if len(hands_sequence) != count or len(face_counts) != count:
            return {"passed": False, "reason_code": "frame_sequence_mismatch"}
        if any(faces >= 2 for faces in face_counts):
            return {"passed": False, "reason_code": "multiple_faces_detected"}

        bounds = []
        coverage = []
        hand_overlap = []
        full = []
        for landmarks, hands, face_count in zip(
            face_landmarks_sequence, hands_sequence, face_counts
        ):
            face_bounds = (
                _bounds([landmarks[index] for index in _FACE_BOUNDS_LANDMARKS])
                if landmarks and len(landmarks) > max(_FACE_BOUNDS_LANDMARKS)
                else None
            )
            points = [_xy(point) for point in (landmarks or [])]
            fraction = (
                sum(point is not None for point in points) / len(points)
                if points else 0.0
            )
            overlaps = any(
                (hand_box := _hand_bounds(hand)) is not None
                and face_bounds is not None
                and _intersection_ratio(face_bounds, hand_box) > 0.0
                for hand in (hands or [])
            )
            bounds.append(face_bounds)
            coverage.append(fraction)
            hand_overlap.append(overlaps)
            full.append(
                face_count == 1
                and face_bounds is not None
                and fraction >= 0.9
                and not overlaps
            )

        partial = [
            hand_overlap[index]
            or (
                face_counts[index] == 1
                and bounds[index] is not None
                and coverage[index] <= 0.65
            )
            for index in range(count)
        ]
        full_positions = [index for index, value in enumerate(full) if value]

        for index in range(count):
            if face_landmarks_sequence[index] is not None or not full_positions:
                continue
            before = [position for position in full_positions if position < index]
            after = [position for position in full_positions if position > index]
            if not before or not after:
                continue
            reference = bounds[before[-1]]
            if not self._stable_bounds(reference, bounds[after[0]]):
                continue
            partial[index] = any(
                (hand_box := _hand_bounds(hand)) is not None
                and _intersection_ratio(reference, hand_box) > 0.0
                for hand in (hands_sequence[index] or [])
            )

        for start, is_partial in enumerate(partial):
            if not is_partial:
                continue
            end = start
            while end + 1 < count and partial[end + 1]:
                end += 1
            if end - start + 1 < self.required_frames:
                continue
            before = [position for position in full_positions if position < start]
            after = [position for position in full_positions if position > end]
            if before and after:
                return {
                    "passed": True,
                    "reason_code": "clear_occlusion_clear",
                    "before_indices": before,
                    "occlusion_indices": list(range(start, end + 1)),
                    "after_indices": after,
                }

        return {
            "passed": False,
            "reason_code": (
                "face_not_restored"
                if any(partial) and not any(
                    full[index] for index in range(count)
                    if any(partial[:index])
                )
                else "occlusion_sequence_not_detected"
            ),
        }

    @staticmethod
    def _stable_bounds(first, second):
        if first is None or second is None:
            return False
        first_width = first[2] - first[0]
        second_width = second[2] - second[0]
        if first_width <= 0 or second_width <= 0:
            return False
        first_center = ((first[0] + first[2]) / 2, (first[1] + first[3]) / 2)
        second_center = ((second[0] + second[2]) / 2, (second[1] + second[3]) / 2)
        return (
            math.hypot(
                first_center[0] - second_center[0],
                first_center[1] - second_center[1],
            ) <= 0.18
            and abs(first_width - second_width) / first_width <= 0.45
        )


class OcclusionChallengeEvaluator:
    """Accumulates one challenge's evidence without retaining camera frames.

    A cover prompt passes on: a clear face, then required_frames covered
    frames in a row (a hand over the target region), then release_frames
    clear frames. Covered frames where Face Mesh lost the face (common under
    a hand) count when a hand covers the target region of the last clear
    face. Up to _MAX_GAP_FRAMES unjudgeable frames in a row inside a run are
    skipped rather than resetting it. A static photo never shows a hand, so
    it never passes. Every frame leaves one entry in ``trace`` (code, region
    overlap, face visible, hands) for the OCCLUSION_ATTEMPT log line; no
    camera data is kept.

    Trace codes: C clear, H hand not over the target, O covered (face
    visible), L covered (face lost, last clear face used), R release,
    G gap (face lost, no covering hand), Q poor quality, M face moved or
    too small, I landmarks incomplete, S hand sweep frame, V already passed.
    """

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
        self.max_occlusion_run = 0
        self.release_count = 0
        self.occlusion_reached = False
        self.passed = False
        self.gap_frames = 0
        self.trace = []
        self._face_reference = None
        # Landmarks and box of the last clear (unoccluded, stable) face and
        # how many frames ago it was seen.
        self._clear_face = None
        self._clear_face_age = None
        self._move_start_x = None
        self._move_last_x = None
        self._move_samples = 0
        self._move_crossed = False
        self._move_direction = None

    def _record(self, code, overlap=0.0, face_visible=False, hands=0):
        if len(self.trace) < 240:
            self.trace.append((code, round(float(overlap), 2), bool(face_visible), int(hands)))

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
            self._clear_face = None
            self._clear_face_age = None
            return False
        return True

    def _reset_run(self):
        self.occlusion_frames = 0
        self.release_count = 0
        self.gap_frames = 0

    def _gap(self, code, face_visible=False, hands=0):
        """An unjudgeable frame: tolerated inside a run up to
        _MAX_GAP_FRAMES in a row, else the run restarts."""
        self.invalid_frames += 1
        self.gap_frames += 1
        if self.gap_frames > _MAX_GAP_FRAMES:
            self.occlusion_frames = 0
            self.release_count = 0
        self._record(code, 0.0, face_visible, hands)

    def _target_regions(self, face_landmarks):
        eye_prompts = {"cover_left_eye", "cover_right_eye"}
        region_prompts = (
            ("cover_left_eye", "cover_right_eye")
            if self.prompt in eye_prompts else (self.prompt,)
        )
        return [_region_for_face(prompt, face_landmarks) for prompt in region_prompts]

    @staticmethod
    def _best_overlap(hands, regions):
        return max(
            (_hand_region_overlap(hand, region) for hand in hands for region in regions),
            default=0.0,
        )

    def _movement_frame(self, hands, face_bounds):
        face_center = (face_bounds[0] + face_bounds[2]) / 2.0
        candidates = []
        for hand in hands:
            bounds = _hand_bounds(hand)
            if bounds is not None:
                candidates.append((bounds[0] + bounds[2]) / 2.0)
        if not candidates:
            self._move_start_x = None
            self._move_last_x = None
            self._move_samples = 0
            self._move_crossed = False
            self._move_direction = None
            return "waiting_for_action"

        self.hand_seen = True
        hand_x = min(
            candidates,
            key=lambda value: abs(value - (self._move_last_x if self._move_last_x is not None else face_center)),
        )
        if self._move_start_x is None:
            if hand_x < face_bounds[0] - 0.02:
                self._move_direction = 1
            elif hand_x > face_bounds[2] + 0.02:
                self._move_direction = -1
            else:
                return "hand_detected"
            self._move_start_x = hand_x
            self._move_last_x = hand_x
            self._move_samples = 1
            return "hand_detected"

        direction = self._move_direction
        end_edge = (
            face_bounds[2] + 0.02
            if direction == 1 else face_bounds[0] - 0.02
        )
        delta = hand_x - self._move_last_x
        if direction * delta < -0.04 or abs(delta) > 0.28:
            self._move_start_x = None
            self._move_last_x = hand_x
            self._move_samples = 0
            self._move_crossed = False
            self._move_direction = None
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

    def _covered(self, overlap, code, face_visible, hands_count):
        self.valid_frames += 1
        self.gap_frames = 0
        self.release_count = 0
        self.occlusion_frames += 1
        self.max_occlusion_run = max(self.max_occlusion_run, self.occlusion_frames)
        if self.initial_clear and self.occlusion_frames >= self.required_frames:
            self.occlusion_reached = True
        self._record(code, overlap, face_visible, hands_count)
        return {"status": "hand_detected", "reason_code": "target_region_occluded"}

    def process_frame(self, face_landmarks, hands_landmarks, quality_ok=True):
        """Process one decoded frame's landmarks and return a public status."""
        if self.passed:
            self._record("V")
            return {"status": "occlusion_verified", "reason_code": "challenge_passed"}
        hands = [
            hand for hand in (hands_landmarks or [])
            if _hand_bounds(hand) is not None
        ]
        if self._clear_face_age is not None:
            self._clear_face_age += 1
        if not quality_ok or not hands and face_landmarks is None:
            self._gap("Q" if not quality_ok else "G", False, len(hands))
            return {
                "status": "insufficient_camera_quality",
                "reason_code": "poor_frame_quality",
            }
        self.hand_seen = self.hand_seen or bool(hands)

        face_bounds = self._face_bounds(face_landmarks)
        if face_bounds is None:
            # Face Mesh lost the face (or it is too small). With a hand over
            # the target region of the last clear face, this is a covered
            # frame; otherwise it cannot be judged.
            reference = (
                self._clear_face
                if self._clear_face is not None
                and self._clear_face_age is not None
                and self._clear_face_age <= _REFERENCE_MAX_AGE_FRAMES
                else None
            )
            if reference is not None and hands:
                landmarks, reference_bounds = reference
                if self.prompt.startswith("move_hand_"):
                    self.valid_frames += 1
                    self.gap_frames = 0
                    status = self._movement_frame(hands, reference_bounds)
                    self._record("S", 0.0, False, len(hands))
                    return {"status": status, "reason_code": "hand_movement_in_progress"}
                regions = [r for r in self._target_regions(landmarks) if r is not None]
                overlap = self._best_overlap(hands, regions)
                if regions and overlap >= _MIN_OCCLUSION_OVERLAP:
                    return self._covered(overlap, "L", False, len(hands))
            self._gap("G", False, len(hands))
            return {
                "status": "insufficient_camera_quality",
                "reason_code": "face_quality_or_motion",
            }
        if not self._face_is_stable(face_bounds):
            self.invalid_frames += 1
            self._reset_run()
            self._record("M", 0.0, True, len(hands))
            return {
                "status": "insufficient_camera_quality",
                "reason_code": "face_quality_or_motion",
            }

        if self.prompt.startswith("move_hand_"):
            self.valid_frames += 1
            self.gap_frames = 0
            if not hands:
                self._clear_face = (face_landmarks, face_bounds)
                self._clear_face_age = 0
            status = self._movement_frame(hands, face_bounds)
            self._record("S" if hands else "C", 0.0, True, len(hands))
            return {"status": status, "reason_code": "hand_movement_in_progress"}

        regions = self._target_regions(face_landmarks)
        if any(region is None for region in regions):
            self._gap("I", True, len(hands))
            return {
                "status": "insufficient_camera_quality",
                "reason_code": "face_landmarks_incomplete",
            }
        overlap = self._best_overlap(hands, regions)
        if overlap >= _MIN_OCCLUSION_OVERLAP:
            return self._covered(overlap, "O", True, len(hands))

        self.valid_frames += 1
        self.gap_frames = 0
        face_hand = any(
            _intersection_ratio(face_bounds, _hand_bounds(hand)) > 0.0 for hand in hands
        )
        if not face_hand:
            # A clear face: the reference for frames where the face is lost.
            self._clear_face = (face_landmarks, face_bounds)
            self._clear_face_age = 0
        if not self.occlusion_reached:
            self.occlusion_frames = 0
            self.initial_clear = True
            self._record("H" if hands else "C", overlap, True, len(hands))
            return {
                "status": "hand_detected" if hands else "waiting_for_action",
                "reason_code": "waiting_for_target_occlusion",
            }

        self.release_count += 1
        self._record("R", overlap, True, len(hands))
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
            "reason_code": (
                "challenge_timeout" if timed_out
                else "face_not_restored" if self.occlusion_reached
                else "occlusion_too_short" if self.max_occlusion_run > 0
                else "requested_action_not_verified"
            ),
            "valid_frames": self.valid_frames,
        }

    def log_summary(self):
        """Per-attempt evidence for the OCCLUSION_ATTEMPT log line."""
        codes = "".join(entry[0] for entry in self.trace)
        return {
            "frames": len(self.trace),
            "valid": self.valid_frames,
            "invalid": self.invalid_frames,
            "face_visible": sum(1 for entry in self.trace if entry[2]),
            "hand_frames": sum(1 for entry in self.trace if entry[3] > 0),
            "covered": codes.count("O") + codes.count("L"),
            "covered_face_lost": codes.count("L"),
            "max_run": self.max_occlusion_run,
            "initial_clear": self.initial_clear,
            "occlusion_reached": self.occlusion_reached,
            "codes": codes or "-",
            "overlaps": ",".join(f"{entry[1]:.2f}" for entry in self.trace) or "-",
            "threshold": _MIN_OCCLUSION_OVERLAP,
        }
