"""dlib at MediaPipe's face box: box conversion, jump detection, and the
known-location encoder (no detector, one jitter, downscaled to a 150 px face)."""
import numpy as np
import pytest

import cv_engine
from api import face_utils
from api.face_utils import FaceEncodingError, get_face_encoding_at


def _points(left, top, right, bottom):
    return [cv_engine.Point(left, top, 0.0), cv_engine.Point(right, bottom, 0.0),
            cv_engine.Point((left + right) / 2, (top + bottom) / 2, 0.0)]


def test_face_box_is_dlib_top_right_bottom_left_in_pixels():
    assert cv_engine.face_box(_points(0.25, 0.2, 0.75, 0.9), 640, 480) == (96, 480, 432, 160)


def test_face_box_clamps_to_the_image_and_rejects_empty_input():
    assert cv_engine.face_box(_points(-0.1, -0.1, 1.2, 1.2), 100, 50) == (0, 100, 50, 0)
    assert cv_engine.face_box(None, 640, 480) is None
    assert cv_engine.face_box(_points(0.5, 0.5, 0.5, 0.5), 640, 480) is None


def _box(cx, cy, width, height=None):
    height = width if height is None else height
    return (cy - height // 2, cx + width // 2, cy + height // 2, cx - width // 2)


@pytest.mark.parametrize("after, jump", [
    (_box(120, 100, 100), False),   # centre +20 px = 20% of width
    (_box(126, 100, 100), True),    # +26 px = 26%
    (_box(100, 126, 100), True),    # vertical shift counts too
    (_box(100, 100, 118), False),   # area +39%
    (_box(100, 100, 120), True),    # area +44%
    (_box(100, 100, 76), True),     # area -42%
])
def test_face_box_jump_thresholds(after, jump):
    jumps = cv_engine.face_box_jumps([_box(100, 100, 100), after])
    assert jumps == ([(0, 1)] if jump else [])


def test_face_box_jumps_compare_across_frames_without_a_face():
    """A swap hidden behind a no-face frame is still a jump."""
    boxes = [_box(100, 100, 100), None, _box(160, 100, 100), _box(160, 100, 100)]
    assert cv_engine.face_box_jumps(boxes) == [(0, 2)]


@pytest.fixture
def captured(monkeypatch):
    calls = []

    def face_encodings(image, known_face_locations=None, num_jitters=1, model="small"):
        calls.append({
            "shape": image.shape,
            "locations": known_face_locations,
            "num_jitters": num_jitters,
            "model": model,
        })
        return [np.full(128, 0.25)]

    def no_detector(*_args, **_kwargs):
        raise AssertionError("the face detector must not run")

    monkeypatch.setattr(face_utils.face_recognition, "face_encodings", face_encodings)
    monkeypatch.setattr(face_utils.face_recognition, "face_locations", no_detector)
    return calls


def test_encoder_downscales_to_a_150_px_face_and_skips_detection(captured):
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    encoding = get_face_encoding_at(image, (90, 520, 390, 220))   # 300 px wide

    assert encoding == [0.25] * 128
    (call,) = captured
    assert call["shape"] == (240, 320, 3)                 # scaled by 0.5
    top, right, bottom, left = call["locations"][0]
    assert right - left == 150
    assert (call["num_jitters"], call["model"]) == (1, "small")


def test_encoder_never_upscales_a_small_face(captured):
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    get_face_encoding_at(image, (100, 220, 200, 120))      # 100 px wide
    (call,) = captured
    assert call["shape"] == (480, 640, 3)
    assert call["locations"] == [(100, 220, 200, 120)]


@pytest.mark.parametrize("box", [(0, 700, 10, 0), (10, 5, 20, 5), ("a", 1, 2, 3), None])
def test_encoder_rejects_invalid_boxes(captured, box):
    with pytest.raises(FaceEncodingError, match="invalid_face_location"):
        get_face_encoding_at(np.zeros((480, 640, 3), dtype=np.uint8), box)
    assert captured == []


def test_real_dlib_encodes_at_a_known_box():
    """Unstubbed: the installed dlib produces a 128-d encoding with no
    detection pass (any pixels work once the box is given)."""
    image = (np.random.default_rng(0).random((480, 640, 3)) * 255).astype(np.uint8)
    encoding = get_face_encoding_at(image, (130, 430, 350, 210))
    assert len(encoding) == 128
