"""ml_signals.score_frame(): real distance-to-baseline scoring.

The encoder is mocked (no face images in the repo); the distance maths,
the reason codes and the score mapping are what is under test.
"""
import numpy as np
import pytest

import escalation
import ml_signals
from _helpers import BASELINE, encoding_at_distance, patch_encoder

IMG = np.full((48, 64, 3), 128, np.uint8)


def test_matching_face_scores_from_its_distance(monkeypatch):
    patch_encoder(monkeypatch, encoding_at_distance(0.3))

    result = ml_signals.score_frame(IMG, BASELINE)

    assert result["signals"]["reason"] == "match"
    assert result["signals"]["face_count"] == 1
    assert result["signals"]["face_distance"] == pytest.approx(0.3)
    assert result["score"] == ml_signals.distance_to_score(0.3)
    assert result["signals"]["face_match"] == result["score"]


def test_the_frame_is_actually_used(monkeypatch):
    """Not a constant: different faces give different scores."""
    patch_encoder(monkeypatch, encoding_at_distance(0.52))
    near = ml_signals.score_frame(IMG, BASELINE)["score"]
    patch_encoder(monkeypatch, encoding_at_distance(0.58))
    far = ml_signals.score_frame(IMG, BASELINE)["score"]
    assert near > far


def test_signals_carry_only_real_values():
    """No placeholder genconvit / geometry keys."""
    result = ml_signals.score_frame(None, BASELINE)
    assert set(result["signals"]) == {"face_match", "face_distance", "face_count", "reason"}


@pytest.mark.parametrize("frame", [None, "x", np.zeros((10, 10), np.uint8),
                                   np.zeros((8, 8, 3), np.float32)])
def test_unusable_frame_is_bad_frame(frame, monkeypatch):
    patch_encoder(monkeypatch)
    result = ml_signals.score_frame(frame, BASELINE)
    assert result["score"] is None
    assert result["signals"]["reason"] == escalation.REASON_BAD_FRAME


def test_no_face(monkeypatch):
    patch_encoder(monkeypatch, face_count=0)
    result = ml_signals.score_frame(IMG, BASELINE)
    assert result["score"] is None
    assert result["signals"]["reason"] == escalation.REASON_NO_FACE
    assert result["signals"]["face_count"] == 0


def test_more_than_one_face(monkeypatch):
    patch_encoder(monkeypatch, face_count=3)
    result = ml_signals.score_frame(IMG, BASELINE)
    assert result["score"] is None
    assert result["signals"]["reason"] == escalation.REASON_MULTIPLE_FACES
    assert result["signals"]["face_count"] == 3


def test_one_face_dlib_could_not_embed_is_no_face(monkeypatch):
    monkeypatch.setattr(ml_signals, "encode_face", lambda f: {
        "encoding": None, "face_count": 1, "elapsed_ms": 0.0})
    result = ml_signals.score_frame(IMG, BASELINE)
    assert result["signals"]["reason"] == escalation.REASON_NO_FACE


@pytest.mark.parametrize("baseline", [None, [], [0.1] * 64, ["a"] * 128,
                                      [float("nan")] * 128])
def test_no_usable_baseline_skips_dlib(baseline, monkeypatch):
    def boom(frame):
        raise AssertionError("dlib must not run without a baseline")

    monkeypatch.setattr(ml_signals, "encode_face", boom)
    result = ml_signals.score_frame(IMG, baseline)
    assert result["score"] is None
    assert result["signals"]["reason"] == escalation.REASON_NO_BASELINE


def test_real_dlib_on_a_faceless_frame_is_no_face():
    """Unmocked: the real detector on a flat image finds no face."""
    result = ml_signals.score_frame(np.full((240, 320, 3), 128, np.uint8), BASELINE)
    assert result["signals"]["reason"] == escalation.REASON_NO_FACE


# ── distance -> score mapping ───────────────────────────────────────────────

def test_mapping_anchors_land_on_the_escalation_thresholds():
    assert ml_signals.distance_to_score(escalation.MATCH_DISTANCE) == escalation.HIGH_THRESHOLD
    assert ml_signals.distance_to_score(escalation.MISMATCH_DISTANCE) == escalation.LOW_THRESHOLD


@pytest.mark.parametrize("distance,kind", [
    (0.0, escalation.GOOD), (0.35, escalation.GOOD), (0.49, escalation.GOOD),
    (0.51, escalation.DOUBT), (0.59, escalation.DOUBT),
    (0.61, escalation.BAD), (0.9, escalation.BAD),
])
def test_distance_bands(distance, kind):
    score = ml_signals.distance_to_score(distance)
    assert escalation.classify({"score": score, "signals": {"reason": "match"}}) == kind


def test_mapping_is_clipped_and_monotonic():
    scores = [ml_signals.distance_to_score(d / 100) for d in range(0, 150)]
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert all(a >= b for a, b in zip(scores, scores[1:]))
    assert scores[0] == 1.0 and scores[-1] == 0.0
