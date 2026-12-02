"""Tests for cv_engine.py's Section 2 real implementations:
extract_landmarks() (MediaPipe Face Mesh) and validate_prompt() (delegates
to validators.livenessEngine.LivenessEngine). estimate_gaze() /
check_gaze_at_target() are already covered in test_gaze.py and untouched
by Section 2 — not re-tested here.
"""
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import cv_engine
from auth_jwt import issue_token
from validators.landmarkUtils import LM


# ── extract_landmarks(): fast synthetic-shape tests (no real face image
# bundled in this repo, no real model inference required) ──────────────────

def _fake_mediapipe_result(points):
    """A MagicMock shaped like MediaPipe's FaceMesh.process() return value,
    carrying `points` (already .x/.y/.z-accessible) as the single face's
    landmark list."""
    face_landmarks = MagicMock()
    face_landmarks.landmark = points
    result = MagicMock()
    result.multi_face_landmarks = [face_landmarks]
    return result


def _fake_no_face_result():
    result = MagicMock()
    result.multi_face_landmarks = []
    return result


def test_extract_landmarks_returns_478_points_synthetic():
    """The 478 contract: 468 face points + 10 iris points (468-477)."""
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    fake_points = [MagicMock(x=i / 1000.0, y=i / 2000.0, z=0.0) for i in range(478)]

    with patch.object(cv_engine, "_face_mesh") as mock_mesh:
        mock_mesh.process.return_value = _fake_mediapipe_result(fake_points)
        landmarks = cv_engine.extract_landmarks(frame)

    assert landmarks is not None
    assert len(landmarks) == 478


def test_extract_landmarks_converts_to_point_with_dual_access():
    """Point must support BOTH tuple indexing (estimate_gaze's contract)
    AND attribute access (validators/landmarkUtils's contract) — that's
    the whole point of the seam documented in cv_engine.py."""
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    fake_points = [MagicMock(x=0.1 * i, y=0.2 * i, z=0.3 * i) for i in range(478)]

    with patch.object(cv_engine, "_face_mesh") as mock_mesh:
        mock_mesh.process.return_value = _fake_mediapipe_result(fake_points)
        landmarks = cv_engine.extract_landmarks(frame)

    p = landmarks[10]
    assert p.x == p[0] == pytest.approx(1.0)
    assert p.y == p[1] == pytest.approx(2.0)
    assert p.z == p[2] == pytest.approx(3.0)


def test_extract_landmarks_returns_none_when_no_face_found():
    frame = np.zeros((64, 64, 3), dtype=np.uint8)

    with patch.object(cv_engine, "_face_mesh") as mock_mesh:
        mock_mesh.process.return_value = _fake_no_face_result()
        assert cv_engine.extract_landmarks(frame) is None


def test_extract_landmarks_returns_none_for_none_frame():
    assert cv_engine.extract_landmarks(None) is None


def test_extract_face_crop_rgb_returns_owned_rgb_crop():
    frame = np.empty((100, 200, 3), dtype=np.uint8)
    frame[:] = (10, 20, 30)
    landmarks = [
        cv_engine.Point(0.25, 0.25, 0.0),
        cv_engine.Point(0.75, 0.75, 0.0),
    ]

    crop = cv_engine.extract_face_crop_rgb(frame, landmarks)

    assert crop is not None
    assert crop.ndim == 3
    assert crop.shape[2] == 3
    assert crop.dtype == np.uint8
    assert crop[0, 0].tolist() == [30, 20, 10]
    frame[:] = 0
    assert crop[0, 0].tolist() == [30, 20, 10]


@pytest.mark.parametrize(
    "frame, landmarks",
    [
        (np.empty((0, 10, 3), dtype=np.uint8), [cv_engine.Point(0.5, 0.5, 0)]),
        (np.zeros((10, 10), dtype=np.uint8), [cv_engine.Point(0.5, 0.5, 0)]),
        (
            np.zeros((10, 10, 3), dtype=np.uint8),
            [cv_engine.Point(float("nan"), 0.5, 0)],
        ),
        (
            np.zeros((10, 10, 3), dtype=np.uint8),
            [cv_engine.Point(0.5, 0.5, 0)],
        ),
    ],
)
def test_extract_face_crop_rgb_rejects_unusable_data(frame, landmarks):
    assert cv_engine.extract_face_crop_rgb(frame, landmarks) is None


@pytest.mark.skipif(
    not os.path.exists(os.path.join(os.path.dirname(__file__), "fixtures", "face.jpg")),
    reason=(
        "No real face image is bundled in this repo (checked: no detectable "
        "face in frontend/src/assets/hero.png). The extract_landmarks() "
        "conversion logic itself is already covered deterministically by "
        "the synthetic-shape tests above. Drop a real face photo at "
        "tests/fixtures/face.jpg to exercise the actual MediaPipe model "
        "end to end and un-skip this test."
    ),
)
def test_extract_landmarks_real_face_image():
    import cv2

    fixture_path = os.path.join(os.path.dirname(__file__), "fixtures", "face.jpg")
    frame = cv2.imread(fixture_path)
    landmarks = cv_engine.extract_landmarks(frame)
    assert landmarks is not None
    assert len(landmarks) == 478


# ── validate_prompt(): delegates to the real engine ─────────────────────────

def _frame(overrides=None):
    """478 neutral Points with a few named landmarks overridden."""
    lm = [cv_engine.Point(0.5, 0.5, 0.0)] * 478
    for name, (x, y) in (overrides or {}).items():
        lm[LM[name]] = cv_engine.Point(x, y, 0.0)
    return lm


EYE_OPEN = {
    "LEFT_EYE_TOP": (0.35, 0.40), "LEFT_EYE_BOT": (0.35, 0.44),
    "RIGHT_EYE_TOP": (0.65, 0.40), "RIGHT_EYE_BOT": (0.65, 0.44),
}
EYE_CLOSED = {
    "LEFT_EYE_TOP": (0.35, 0.42), "LEFT_EYE_BOT": (0.35, 0.421),
    "RIGHT_EYE_TOP": (0.65, 0.42), "RIGHT_EYE_BOT": (0.65, 0.421),
}
NEUTRAL_POSE = {"FOREHEAD": (0.5, 0.2), "CHIN": (0.5, 0.8), "NOSE_TIP": (0.5, 0.5)}
NOD_POSE = {"FOREHEAD": (0.5, 0.2), "CHIN": (0.5, 0.8), "NOSE_TIP": (0.5, 0.6)}


def test_validate_prompt_blink_then_nod_passes():
    """Hand-built landmark sequence: open eyes -> closed -> reopen (one
    full blink cycle) -> head tilts down (nod). Exercises the real engine
    through cv_engine.validate_prompt end to end."""
    seq, ts, t = [], [], 0

    for _ in range(3):
        seq.append(_frame({**EYE_OPEN, **NEUTRAL_POSE})); ts.append(t); t += 150
    for _ in range(2):
        seq.append(_frame({**EYE_CLOSED, **NEUTRAL_POSE})); ts.append(t); t += 150
    seq.append(_frame({**EYE_OPEN, **NEUTRAL_POSE})); ts.append(t); t += 150  # completes blink
    for _ in range(3):
        seq.append(_frame({**EYE_OPEN, **NOD_POSE})); ts.append(t); t += 150

    assert cv_engine.validate_prompt("blink_nod", seq, ts) is True


def test_validate_prompt_static_sequence_fails():
    """Eyes never close, head never moves -> no blink, no nod -> fails."""
    seq = [_frame({**EYE_OPEN, **NEUTRAL_POSE}) for _ in range(10)]
    ts = [i * 150 for i in range(10)]

    assert cv_engine.validate_prompt("blink_nod", seq, ts) is False


def test_validate_prompt_eyes_dip_without_reopening_does_not_count_as_blink():
    """Regression guard for the open->closed->open fix: eyes go from open
    to closed and STAY closed (never reopen) — no completed blink cycle,
    so the "blink" step of a sequential prompt must never advance."""
    seq, ts, t = [], [], 0
    for _ in range(3):
        seq.append(_frame({**EYE_OPEN, **NEUTRAL_POSE})); ts.append(t); t += 150
    for _ in range(10):
        seq.append(_frame({**EYE_CLOSED, **NEUTRAL_POSE})); ts.append(t); t += 150

    assert cv_engine.validate_prompt("blink_nod", seq, ts) is False


def test_validate_prompt_serializes_shared_engine_state(monkeypatch):
    active_calls = 0
    max_active_calls = 0
    state_lock = threading.Lock()

    def concurrent_validation(*_args):
        nonlocal active_calls, max_active_calls
        with state_lock:
            active_calls += 1
            max_active_calls = max(max_active_calls, active_calls)
        time.sleep(0.03)
        with state_lock:
            active_calls -= 1
        return False

    monkeypatch.setattr(
        cv_engine._liveness_engine, "validate_prompt", concurrent_validation
    )
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(
            lambda _index: cv_engine.validate_prompt("blink_nod", [], []),
            range(2),
        ))

    assert results == [False, False]
    assert max_active_calls == 1


# ── Optional: gaze end to end through the REAL extract_landmarks() seam ─────
# (estimate_gaze/check_gaze_at_target themselves are untouched — this just
# confirms the 468->478 fix actually unblocks the whole HTTP pipeline now
# that extract_landmarks() can supply the iris landmarks gaze needs.)

RIGHT_EYE_CORNERS = {"outer": 33, "inner": 133}
LEFT_EYE_CORNERS = {"outer": 263, "inner": 362}
RIGHT_EYE_LIDS = {"top": 159, "bottom": 145}
LEFT_EYE_LIDS = {"top": 386, "bottom": 374}


def _gaze_points(offset_x=0.0, offset_y=0.0):
    """478 synthetic MediaPipe-shaped landmarks (MagicMocks with .x/.y/.z)
    with both eyes' corners/lids/iris positioned so cv_engine.estimate_gaze()
    reads roughly (sign(offset_x), sign(offset_y)) once offset is nonzero."""
    pts = [MagicMock(x=0.5, y=0.5, z=0.0) for _ in range(478)]

    def set_eye(corners, lids, iris_idxs, cx):
        pts[corners["outer"]] = MagicMock(x=cx - 0.05, y=0.50, z=0.0)
        pts[corners["inner"]] = MagicMock(x=cx + 0.05, y=0.50, z=0.0)
        pts[lids["top"]] = MagicMock(x=cx, y=0.48, z=0.0)
        pts[lids["bottom"]] = MagicMock(x=cx, y=0.52, z=0.0)
        ix, iy = cx + offset_x, 0.50 + offset_y
        for idx in iris_idxs:
            pts[idx] = MagicMock(x=ix, y=iy, z=0.0)

    set_eye(RIGHT_EYE_CORNERS, RIGHT_EYE_LIDS, cv_engine.RIGHT_EYE_IRIS, cx=0.35)
    set_eye(LEFT_EYE_CORNERS, LEFT_EYE_LIDS, cv_engine.LEFT_EYE_IRIS, cx=0.65)

    return pts


def test_gaze_verify_passes_end_to_end_via_real_extract_landmarks_pipeline(monkeypatch):
    """Drives a synthetic 478-landmark gaze sequence through the actual
    /enroll/gaze-verify HTTP endpoint (real extract_landmarks() + real
    estimate_gaze()/check_gaze_at_target()), not just unit-level calls."""
    from fastapi.testclient import TestClient

    import api.main as m
    import sessions

    client = TestClient(m.app)
    # A join gaze session also checks each step's face against the enrolled
    # one (dlib is stubbed here; this test is about the landmark path).
    enrolled = {"phone": "+919876543210", "face_encoding": [0.1] * 128}
    monkeypatch.setattr(
        m, "users_collection",
        MagicMock(find_one=lambda query: enrolled if query == {"phone": "+919876543210"} else None),
    )
    monkeypatch.setattr(m.ml_signals, "compute_encoding_at", lambda _frame, _box: [0.1] * 128)

    headers = {"Authorization": f"Bearer {issue_token('+919876543210')}"}

    r = client.get("/enroll/gaze-challenge", params={"dot_count": 1}, headers=headers)
    session_id = r.json()["session_id"]

    # Deterministic target so the synthetic offset direction is known —
    # reveal_gaze() picks the target lazily (random.choice) rather than at
    # challenge-creation time, so the target is fixed here, at reveal.
    with patch("sessions.random.choice", return_value=(1.0, 0.0)):
        r = client.get("/enroll/gaze-reveal", params={"session_id": session_id, "index": 0}, headers=headers)
    target = r.json()
    assert (target["x"], target["y"]) == (1.0, 0.0)

    call_count = {"n": 0}

    def fake_process(_rgb):
        call_count["n"] += 1
        # First 3 frames establish the neutral baseline; later frames move
        # the iris toward image-right (matching target_x=1.0).
        # 0.01 -> gaze_x 0.2, a realistic move (larger jumps from the
        # median are dropped as tracking spikes).
        offset = 0.0 if call_count["n"] <= 3 else 0.01
        return _fake_mediapipe_result(_gaze_points(offset_x=offset))

    frame_b64 = _tiny_png_b64()
    with patch.object(cv_engine._face_mesh, "process", side_effect=fake_process):
        # Client clock = server clock: frames from just after the reveal; the
        # target appears after 2 fixation frames, the eyes move 180 ms later.
        timestamps = [target["revealed_at"] + 10 + 150 * i for i in range(8)]
        r = client.post("/enroll/gaze-verify", headers=headers, json={
            "session_id": session_id,
            "index": 0,
            "frames": [frame_b64] * 8,
            "timestamps": timestamps,
            "target_shown_at": timestamps[2] - 30,
        })

    body = r.json()
    assert body["ok"] is True, body
    # The step's dlib check runs in the background at MediaPipe's face box.
    session = sessions.SESSIONS[session_id]
    assert m._await_gaze_identity(session, timeout=10)
    assert session["gaze_step_encodings"][0] == pytest.approx([0.1] * 128)


def _tiny_png_b64():
    import base64

    import cv2

    img = np.zeros((16, 16, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")
