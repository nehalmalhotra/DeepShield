"""Real dlib encoder -- no mocks. Identity tests on real photos come in Task 5."""
import numpy as np
import pytest

import ml_signals


def test_blank_frame_has_no_face():
    blank = np.full((720, 1280, 3), 128, np.uint8)
    result = ml_signals.encode_face(blank)
    assert result["face_count"] == 0
    assert result["encoding"] is None
    assert ml_signals.compute_encoding(blank) is None


@pytest.mark.parametrize("bad", [
    None,
    "not an image",
    np.zeros((10, 10), np.uint8),          # greyscale, no channel axis
    np.zeros((0, 0, 3), np.uint8),         # empty
    np.zeros((64, 64, 3), np.float32),     # wrong dtype
])
def test_unusable_input_is_none_not_an_exception(bad):
    assert ml_signals.compute_encoding(bad) is None


def test_large_frames_are_downscaled_to_rgb_before_detection(monkeypatch):
    seen = {}
    real_locations = ml_signals.face_recognition.face_locations

    def spy(img, **kwargs):          # records the input, still runs real dlib
        seen["shape"] = img.shape
        return real_locations(img, **kwargs)

    monkeypatch.setattr(ml_signals.face_recognition, "face_locations", spy)
    ml_signals.compute_encoding(np.full((1080, 1920, 3), 128, np.uint8))
    assert max(seen["shape"][:2]) == ml_signals.MAX_SIDE_PX
    assert seen["shape"][2] == 3
