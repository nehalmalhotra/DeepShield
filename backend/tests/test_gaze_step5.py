"""Step 5 gaze fixes, on synthetic landmark sequences (no camera):

a. the baseline comes from frames before the target appeared (timed capture)
b. eye openness is scale-free; a turned face is not a counted attempt
c. the centre is never a target
d. vertical gaze is measured against the eye corners; GAZE_VERTICAL_MODE
   off (default) judges x only, shadow also shows straight up/down targets
   and passes them unjudged, on judges both axes
e. (client side, GazeChallenge.test.jsx) enough frames per attempt
f. outliers are judged per phase
g. eye movement starting sooner than GAZE_MIN_REACTION_MS after the target
   appeared fails the attempt
"""
import math
import random

import pytest

import cv_engine
import gaze_config
import sessions
import api.main as main
from tests.test_gaze_join_identity import gaze_env, timed_capture  # noqa: F401 (fixture)

ASPECT = 4.0 / 3.0


def face(iris_dx=0.0, iris_dy=0.0, lid_gap=0.04, lid_shift=0.0, scale=1.0,
         yaw=0.0, roll_degrees=0.0):
    """478 landmarks of a level face centred at (0.5, 0.5).

    Eyes are 0.10*scale wide (normalized x), lids lid_gap*scale apart,
    shifted by lid_shift*scale (lids follow the eye up and down); the iris
    sits at the eye centre plus (iris_dx, iris_dy)*scale. yaw is the
    landmarkUtils.getYaw value; roll rotates the whole face in pixel space.
    """
    s = scale
    points = [(0.5, 0.5)] * 478

    def put(index, x, y):
        points[index] = (x, y)

    for centre_x, outer, inner, top, bottom, iris in (
        (0.5 - 0.10 * s, cv_engine.RIGHT_EYE_OUTER, cv_engine.RIGHT_EYE_INNER,
         cv_engine.RIGHT_EYE_TOP, cv_engine.RIGHT_EYE_BOTTOM, cv_engine.RIGHT_EYE_IRIS),
        (0.5 + 0.10 * s, cv_engine.LEFT_EYE_OUTER, cv_engine.LEFT_EYE_INNER,
         cv_engine.LEFT_EYE_TOP, cv_engine.LEFT_EYE_BOTTOM, cv_engine.LEFT_EYE_IRIS),
    ):
        put(outer, centre_x - 0.05 * s if outer == cv_engine.RIGHT_EYE_OUTER else centre_x + 0.05 * s, 0.5)
        put(inner, centre_x + 0.05 * s if inner == cv_engine.RIGHT_EYE_INNER else centre_x - 0.05 * s, 0.5)
        put(top, centre_x, 0.5 - lid_gap * s / 2 + lid_shift * s)
        put(bottom, centre_x, 0.5 + lid_gap * s / 2 + lid_shift * s)
        for index in iris:
            put(index, centre_x + iris_dx * s, 0.5 + iris_dy * s)
    put(234, 0.5 - 0.25 * s, 0.5)                    # cheeks: width 0.5*s
    put(454, 0.5 + 0.25 * s, 0.5)
    put(1, 0.5 - yaw * 0.5 * s, 0.52)                 # nose tip -> getYaw == yaw
    put(10, 0.5, 0.5 - 0.3 * s)                       # forehead / chin
    put(152, 0.5, 0.5 + 0.3 * s)

    if roll_degrees:
        angle = math.radians(roll_degrees)
        cos, sin = math.cos(angle), math.sin(angle)

        def rotate(x, y):
            px, py = (x - 0.5) * ASPECT, y - 0.5
            return 0.5 + (px * cos - py * sin) / ASPECT, 0.5 + px * sin + py * cos

        points = [rotate(x, y) for x, y in points]
    return [cv_engine.Point(x, y, 0.0) for x, y in points]


def gx_offset(gx):
    """iris_dx giving estimate_gaze x == gx (face() eyes are 0.10 wide; iris_dx
    is scaled with the face, so this holds at any scale)."""
    return gx * 0.05


def timed(sequence_before, sequence_after, step_ms=100.0, still_frames=2):
    """(landmarks, timestamps, target_shown_at) for a fixation + target capture.

    The target appears half a step before the first target-phase frame. The
    eyes stay where the fixation ended for `still_frames` more frames (a
    human reaction: with the defaults, sequence_after starts 250 ms after
    the target appeared)."""
    reacting = [sequence_before[-1]] * still_frames if sequence_before else []
    landmarks = list(sequence_before) + reacting + list(sequence_after)
    timestamps = [1000.0 + step_ms * i for i in range(len(landmarks))]
    shown = timestamps[len(sequence_before)] - step_ms / 2
    return landmarks, timestamps, shown


# ── a. baseline from before the target ─────────────────────────────────────

def test_a_fast_saccade_fails_the_leading_frame_baseline_but_passes_timed():
    """Session 870: frame 0 was dropped as closed-eye, so the old baseline
    was taken after the eyes had moved (measured dx 0.0125 vs ~0.06)."""
    blink = face(lid_gap=0.002)
    moved = face(iris_dx=gx_offset(0.06))
    rest = face()

    # Old client: capture starts with the dot, the eyes are on it by frame 1.
    old_capture = [blink] + [moved] * 9
    legacy = cv_engine.gaze_check_detail(old_capture, 1.0, 0.0, frame_aspect=ASPECT)
    assert legacy["passed"] is False and legacy["baseline_source"] == "leading_frames"

    # New client: ~500 ms on the centre dot first, then the target.
    landmarks, timestamps, shown = timed([blink, rest, rest, rest, rest], [moved] * 15)
    detail = cv_engine.gaze_check_detail(
        landmarks, 1.0, 0.0, timestamps=timestamps, target_shown_at=shown, frame_aspect=ASPECT,
    )
    assert detail["baseline_source"] == "pre_target"
    assert detail["baseline"][0] == pytest.approx(0.0)
    assert detail["dx"] == pytest.approx(0.06)
    assert detail["passed"] is True


def test_a_timed_capture_needs_baseline_frames_before_the_target():
    landmarks, timestamps, shown = timed([face()], [face(iris_dx=gx_offset(0.1))] * 15)
    detail = cv_engine.gaze_check_detail(
        landmarks, 1.0, 0.0, timestamps=timestamps, target_shown_at=shown,
    )
    assert (detail["passed"], detail["reason"]) == (False, "insufficient_baseline_frames")


def test_a_fixed_stare_still_fails_a_timed_capture():
    stare = face(iris_dx=gx_offset(0.1))
    landmarks, timestamps, shown = timed([stare] * 5, [stare] * 15)
    assert cv_engine.check_gaze_at_target(
        landmarks, 1.0, 0.0, timestamps=timestamps, target_shown_at=shown,
    ) is False


# ── b. closed eyes and turned faces ────────────────────────────────────────

def test_eye_openness_does_not_depend_on_distance_from_the_camera():
    near = cv_engine.eye_openness(face(scale=1.0), ASPECT)
    far = cv_engine.eye_openness(face(scale=0.5), ASPECT)
    assert near == pytest.approx(far)


@pytest.mark.parametrize("raw_gap", [0.0231, 0.0246, 0.0254, 0.025, 0.037])
def test_open_eyes_the_old_rule_called_closed_are_open(raw_gap):
    """Live: 0.0231 and 0.0246 were flagged closed (effective cut ~0.025)
    while normal open eyes measure 0.025-0.037 (normalized y, 480 px)."""
    scale = 0.75                                   # eye 0.075 wide = 48 px at 640
    eye = face(lid_gap=raw_gap / scale, scale=scale)
    assert cv_engine.eye_lid_gap(eye) == pytest.approx(raw_gap)
    assert cv_engine.is_closed_eye_gaze(eye, frame_aspect=ASPECT) is False


def test_eye_openness_is_reported_for_every_landmarked_frame():
    scale = 0.75
    open_eye = face(lid_gap=0.03 / scale, scale=scale)
    blink = face(lid_gap=0.006 / scale, scale=scale)
    detail = cv_engine.gaze_check_detail([open_eye] * 4 + [blink], 1.0, 0.0, frame_aspect=ASPECT)
    expected_open = cv_engine.eye_openness(open_eye, ASPECT)
    assert detail["eye_openness_min"] == pytest.approx(cv_engine.eye_openness(blink, ASPECT))
    assert detail["eye_openness_median"] == pytest.approx(expected_open)
    assert detail["eye_openness_max"] == pytest.approx(expected_open)
    assert detail["eye_openness_min"] < detail["closed_eye_ratio"] < expected_open
    assert detail["closed_eye_frames"] == 1


def test_a_blink_is_still_closed():
    scale = 0.75
    blink = face(lid_gap=0.006 / scale, scale=scale)   # lids ~3 px apart
    assert cv_engine.is_closed_eye_gaze(blink, frame_aspect=ASPECT) is True


def test_a_turned_face_is_not_a_counted_attempt():
    turned = [face(yaw=0.3, iris_dx=gx_offset(0.1 * (i > 2))) for i in range(10)]
    detail = cv_engine.gaze_check_detail(turned, 1.0, 0.0)
    assert (detail["passed"], detail["counted"], detail["reason"]) == (
        False, False, "face_not_frontal",
    )
    assert detail["median_abs_yaw"] == pytest.approx(0.3)

    slight = [face(yaw=0.1)] * 3 + [face(yaw=0.1, iris_dx=gx_offset(0.1))] * 7
    detail = cv_engine.gaze_check_detail(slight, 1.0, 0.0)
    assert detail["counted"] is True and detail["passed"] is True


# ── c. no centre target ────────────────────────────────────────────────────

def test_the_centre_is_never_a_target_and_cannot_be_passed_by_a_still_image():
    assert (0.0, 0.0) not in sessions.GAZE_TARGET_POOL
    still = [face()] * 10
    detail = cv_engine.gaze_check_detail(still, 0.0, 0.0)
    assert (detail["passed"], detail["reason"]) == (False, "unsupported_target")


def test_the_pool_is_horizontal_only_while_vertical_is_off():
    assert gaze_config.GAZE_VERTICAL_MODE == "off"
    assert sessions.GAZE_TARGET_POOL == sessions.GAZE_HORIZONTAL_TARGETS
    assert all(abs(x) == 1.0 for x, _y in sessions.GAZE_TARGET_POOL)
    assert len(sessions.GAZE_TARGET_POOL) >= sessions.GAZE_ENROLL_DOT_COUNT


# ── d. vertical against the eye corners ────────────────────────────────────

def _old_lid_relative_gy(landmarks):
    """The previous vertical measure: iris position between the lids."""
    values = []
    for iris, top, bottom in (
        (cv_engine.RIGHT_EYE_IRIS, cv_engine.RIGHT_EYE_TOP, cv_engine.RIGHT_EYE_BOTTOM),
        (cv_engine.LEFT_EYE_IRIS, cv_engine.LEFT_EYE_TOP, cv_engine.LEFT_EYE_BOTTOM),
    ):
        iris_y = sum(landmarks[i][1] for i in iris) / len(iris)
        y_min, y_max = sorted((landmarks[top][1], landmarks[bottom][1]))
        values.append(((iris_y - y_min) / (y_max - y_min) - 0.5) * 2.0)
    return sum(values) / 2


def test_downward_gaze_reads_down_consistently_when_the_lids_follow_the_eye():
    """Looking down moves the iris AND the lids; the lid-relative measure
    then reads ~0 plus noise, with either sign (live: +0.11 and -0.06 for
    the same target). Against the corners the sign is consistently down."""
    rng = random.Random(7)
    old_signs, new_dys = set(), []
    for _attempt in range(20):
        frames = []
        for i in range(20):
            down = 0.008 if i >= 5 else 0.0
            jitter = rng.uniform(-0.0015, 0.0015)
            frames.append(face(iris_dy=down + jitter, lid_shift=down + rng.uniform(-0.0015, 0.0015)))
        old = [_old_lid_relative_gy(f) for f in frames]
        old_signs.add(math.copysign(1, sum(old[5:]) / 15 - sum(old[:5]) / 5))
        gy = [cv_engine.estimate_gaze(f, ASPECT)[1] for f in frames]
        new_dys.append(sum(gy[5:]) / 15 - sum(gy[:5]) / 5)
    assert old_signs == {1.0, -1.0}               # the old measure flips sign
    assert all(dy > 0.03 for dy in new_dys)       # the new one never does


def test_vertical_measure_is_unaffected_by_head_roll():
    level = cv_engine.estimate_gaze(face(iris_dy=0.01), ASPECT)
    rolled = cv_engine.estimate_gaze(face(iris_dy=0.01, roll_degrees=12), ASPECT)
    assert rolled[1] == pytest.approx(level[1], abs=1e-6)


def test_with_vertical_off_targets_are_judged_on_x_only():
    landmarks, timestamps, shown = timed([face()] * 5, [face(iris_dx=gx_offset(0.1))] * 15)
    kwargs = dict(timestamps=timestamps, target_shown_at=shown, frame_aspect=ASPECT)
    corner = cv_engine.gaze_check_detail(landmarks, 1.0, 1.0, **kwargs)
    assert (corner["passed"], corner["y_required"], corner["vertical_mode"]) == (True, False, "off")
    vertical_only = cv_engine.gaze_check_detail(landmarks, 0.0, 1.0, **kwargs)
    assert (vertical_only["passed"], vertical_only["reason"]) == (False, "unsupported_target")


def _vertical_capture(iris_dy, iris_dx=0.0):
    rest, moved = face(), face(iris_dx=iris_dx, iris_dy=iris_dy, lid_shift=iris_dy)
    landmarks, timestamps, shown = timed([rest] * 5, [moved] * 15)
    return landmarks, dict(timestamps=timestamps, target_shown_at=shown, frame_aspect=ASPECT)


def test_the_signed_vertical_measure_is_logged_in_every_mode():
    up, kwargs = _vertical_capture(-0.008, iris_dx=gx_offset(0.1))
    detail = cv_engine.gaze_check_detail(up, 1.0, -1.0, **kwargs)
    assert detail["passed"] is True                       # off: x only
    assert detail["dy_signed"] < -0.03                    # eyes went up
    assert detail["dy_peak_up"] == pytest.approx(-detail["dy_signed"])
    assert detail["dy_peak_down"] == pytest.approx(0.0, abs=1e-9)
    assert (detail["baseline_frame_count"], detail["target_frame_count"]) == (5, 17)
    assert detail["target"] == (1.0, -1.0)


def test_shadow_shows_all_eight_directions_without_the_centre(monkeypatch):
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("GAZE_VERTICAL_MODE", "shadow")
    assert gaze_config._vertical_mode() == "shadow"
    pool = sessions.GAZE_HORIZONTAL_TARGETS + sessions.GAZE_VERTICAL_ONLY_TARGETS
    assert sorted(pool) == sorted(
        (x, y) for x in (-1.0, 0.0, 1.0) for y in (-1.0, 0.0, 1.0) if (x, y) != (0.0, 0.0)
    )


@pytest.mark.parametrize("app_env", ["production", "test"])
def test_shadow_is_refused_outside_development(monkeypatch, app_env):
    monkeypatch.setenv("APP_ENV", app_env)
    monkeypatch.setenv("GAZE_VERTICAL_MODE", "shadow")
    with pytest.raises(RuntimeError, match="development"):
        gaze_config._vertical_mode()


def test_the_old_flag_and_unknown_modes_are_refused(monkeypatch):
    monkeypatch.setenv("GAZE_VERTICAL_ENABLED", "false")
    with pytest.raises(RuntimeError, match="GAZE_VERTICAL_MODE"):
        gaze_config._vertical_mode()
    monkeypatch.delenv("GAZE_VERTICAL_ENABLED")
    monkeypatch.setenv("GAZE_VERTICAL_MODE", "maybe")
    with pytest.raises(RuntimeError):
        gaze_config._vertical_mode()
    monkeypatch.setenv("GAZE_VERTICAL_MODE", "ON")
    assert gaze_config._vertical_mode() == "on"


def test_shadow_passes_straight_up_and_down_whatever_the_eyes_do(monkeypatch):
    monkeypatch.setattr(cv_engine, "GAZE_VERTICAL_MODE", "shadow")
    still, kwargs = _vertical_capture(0.0)
    for target_y in (-1.0, 1.0):
        detail = cv_engine.gaze_check_detail(still, 0.0, target_y, **kwargs)
        assert (detail["passed"], detail["reason"]) == (True, "shadow_vertical_only")
        assert detail["dy_signed"] == pytest.approx(0.0, abs=1e-9)
        assert detail["reaction_axis"] == "y"
    centre = cv_engine.gaze_check_detail(still, 0.0, 0.0, **kwargs)
    assert centre["reason"] == "unsupported_target"


def test_shadow_judges_corners_on_x_only(monkeypatch):
    monkeypatch.setattr(cv_engine, "GAZE_VERTICAL_MODE", "shadow")
    wrong_way, kwargs = _vertical_capture(0.008, iris_dx=gx_offset(0.1))   # down, not up
    detail = cv_engine.gaze_check_detail(wrong_way, 1.0, -1.0, **kwargs)
    assert (detail["passed"], detail["y_required"]) == (True, False)
    assert detail["dy_signed"] > 0.03
    no_x, kwargs = _vertical_capture(-0.008)
    assert cv_engine.gaze_check_detail(no_x, 1.0, -1.0, **kwargs)["reason"] == "no_x_movement"


def test_with_vertical_on_a_downward_target_needs_downward_movement(monkeypatch):
    monkeypatch.setattr(cv_engine, "GAZE_VERTICAL_MODE", "on")
    down, kwargs = _vertical_capture(0.008)
    assert cv_engine.gaze_check_detail(down, 0.0, 1.0, **kwargs)["passed"] is True
    still, kwargs = _vertical_capture(0.0)
    assert cv_engine.gaze_check_detail(still, 0.0, 1.0, **kwargs)["reason"] == "no_y_movement"


def test_with_vertical_on_up_is_judged_like_down(monkeypatch):
    monkeypatch.setattr(cv_engine, "GAZE_VERTICAL_MODE", "on")
    up, kwargs = _vertical_capture(-0.008, iris_dx=gx_offset(0.1))
    assert cv_engine.gaze_check_detail(up, 1.0, -1.0, **kwargs)["passed"] is True
    assert cv_engine.gaze_check_detail(up, -1.0, -1.0, **kwargs)["reason"] == "no_x_movement"
    straight_up, kwargs = _vertical_capture(-0.008)
    assert cv_engine.gaze_check_detail(straight_up, 0.0, -1.0, **kwargs)["passed"] is True
    down_instead = cv_engine.gaze_check_detail(up, 1.0, 1.0, **kwargs)
    assert (down_instead["passed"], down_instead["reason"]) == (False, "no_y_movement")


# ── f. outliers per phase ──────────────────────────────────────────────────

def test_a_large_genuine_move_keeps_its_baseline_in_a_timed_capture():
    """Judged against the whole capture's median, a move larger than
    GAZE_OUTLIER_MAX_DEVIATION throws away the frames before it."""
    rest, far = face(), face(iris_dx=gx_offset(0.35))
    legacy = cv_engine.gaze_check_detail([rest] * 3 + [far] * 12, 1.0, 0.0)
    assert legacy["passed"] is False and legacy["outlier_frames"] == 3

    landmarks, timestamps, shown = timed([rest] * 5, [far] * 15)
    detail = cv_engine.gaze_check_detail(
        landmarks, 1.0, 0.0, timestamps=timestamps, target_shown_at=shown,
    )
    assert detail["passed"] is True and detail["baseline_frame_count"] == 5
    # Only the 2 frames before the eyes moved, judged within the target phase.
    assert detail["outlier_frames"] == 2
    assert detail["dx"] == pytest.approx(0.35)


def test_a_tracking_spike_inside_a_phase_is_still_dropped():
    rest, moved = face(), face(iris_dx=gx_offset(0.08))
    spike = face(iris_dx=gx_offset(-0.9))
    landmarks, timestamps, shown = timed([rest, rest, spike, rest, rest], [moved] * 15)
    detail = cv_engine.gaze_check_detail(
        landmarks, 1.0, 0.0, timestamps=timestamps, target_shown_at=shown,
    )
    assert detail["outlier_frames"] == 1
    assert detail["baseline"][0] == pytest.approx(0.0)
    assert detail["passed"] is True


# ── g. reaction timing ─────────────────────────────────────────────────────

def _reaction_capture(still_frames, step_ms=100.0):
    rest, moved = face(), face(iris_dx=gx_offset(0.1))
    landmarks, timestamps, shown = timed(
        [rest] * 5, [moved] * 15, step_ms=step_ms, still_frames=still_frames,
    )
    return cv_engine.gaze_check_detail(
        landmarks, 1.0, 0.0, timestamps=timestamps, target_shown_at=shown,
        frame_aspect=ASPECT,
    )


@pytest.mark.parametrize("still_frames, reaction_ms", [(0, 50.0), (1, 150.0), (2, 250.0)])
def test_reaction_latency_is_measured_from_the_target(still_frames, reaction_ms):
    detail = _reaction_capture(still_frames)
    assert detail["reaction_axis"] == "x"
    assert detail["reaction_ms"] == pytest.approx(reaction_ms)
    assert detail["min_reaction_ms"] == cv_engine.GAZE_MIN_REACTION_MS == 120.0


def test_a_movement_sooner_than_the_minimum_reaction_fails():
    detail = _reaction_capture(0)                     # moved 50 ms after the target
    assert (detail["passed"], detail["counted"], detail["reason"]) == (
        False, True, "reaction_too_fast",
    )
    assert detail["dx"] == pytest.approx(0.1)         # the movement itself was fine
    assert _reaction_capture(1)["passed"] is True     # 150 ms


def test_a_movement_later_than_the_maximum_reaction_fails():
    assert cv_engine.GAZE_MAX_REACTION_MS == 1000.0
    late = _reaction_capture(10)                      # moved 1050 ms after the target
    assert late["reaction_ms"] == pytest.approx(1050.0)
    assert (late["passed"], late["counted"], late["reason"]) == (
        False, True, "reaction_too_slow",
    )
    assert late["dx"] == pytest.approx(0.1)           # the movement itself was fine
    assert late["max_reaction_ms"] == 1000.0
    on_time = _reaction_capture(9)                    # 950 ms
    assert (on_time["reaction_ms"], on_time["passed"]) == (pytest.approx(950.0), True)


def test_the_reaction_window_must_be_a_window():
    import os
    import subprocess
    import sys

    backend = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    result = subprocess.run(
        [sys.executable, "-c", "import cv_engine"],
        cwd=backend,
        env={**os.environ, "GAZE_MIN_REACTION_MS": "300", "GAZE_MAX_REACTION_MS": "200"},
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode != 0
    assert "GAZE_MAX_REACTION_MS must be greater" in result.stderr


def test_onset_is_half_the_peak_not_an_early_noisy_frame():
    rest = face()
    half = face(iris_dx=gx_offset(0.025))              # a quarter of the 0.1 peak
    moved = face(iris_dx=gx_offset(0.1))
    # 50 ms: a noise frame; 150 ms: back at rest; 250 ms: drifting; 350 ms: there.
    landmarks, timestamps, shown = timed(
        [rest] * 5, [half, rest, half] + [moved] * 12, still_frames=0,
    )
    detail = cv_engine.gaze_check_detail(
        landmarks, 1.0, 0.0, timestamps=timestamps, target_shown_at=shown,
    )
    assert detail["reaction_ms"] == pytest.approx(350.0)
    assert detail["passed"] is True


LIVE_3A8EC06C_X = [-0.0139, 0.0127, -0.0186, -0.0086, 0.0091, 0.0127, 0.0148, 0.012, 0.0177, 0.0526, 0.0544, 0.0366, 0.0616, 0.0601, 0.0675, 0.0608, 0.0714, 0.064, 0.0509, 0.0319, 0.0472, 0.0342, 0.0516, 0.0581, 0.0515]


def test_live_session_3a8ec06c_baseline_noise_is_not_a_too_fast_reaction():
    """Live session 3a8ec06c index=1 attempt=1 (target (1,-1), frames every
    100 ms, the target appearing 495 ms into the capture): the old rule read
    the +-0.01 noise on frames 5-8 as the start (reaction_ms=6) and failed a
    genuine attempt whose eyes moved at frame 9. Replayed from its logged x."""
    x = LIVE_3A8EC06C_X
    frames = [face(iris_dx=gx_offset(value)) for value in x]
    timestamps = [1000.0 + 100.0 * i for i in range(len(frames))]
    shown = timestamps[0] + 495.0
    detail = cv_engine.gaze_check_detail(
        frames, 1.0, -1.0, timestamps=timestamps, target_shown_at=shown,
        frame_aspect=ASPECT,
    )
    assert (detail["baseline_frame_count"], detail["target_frame_count"]) == (5, 20)
    assert detail["baseline"][0] == pytest.approx(-0.0086, abs=1e-4)
    assert detail["dx"] == pytest.approx(0.0800, abs=1e-4)
    # Frame 9: 900 ms into the capture, 405 ms after the target appeared.
    assert detail["reaction_ms"] == pytest.approx(405.0)
    assert (detail["passed"], detail["reason"]) == (True, "pass")
    # The same eyes 30 ms after the target are still too fast.
    early = cv_engine.gaze_check_detail(
        frames, 1.0, -1.0, timestamps=timestamps, target_shown_at=timestamps[9] - 30,
        frame_aspect=ASPECT,
    )
    assert early["reaction_ms"] == pytest.approx(30.0)
    assert early["reason"] == "reaction_too_fast"


def test_an_untimed_capture_has_no_reaction_and_is_not_rejected_for_it():
    rest, moved = face(), face(iris_dx=gx_offset(0.1))
    detail = cv_engine.gaze_check_detail([rest] * 3 + [moved] * 7, 1.0, 0.0)
    assert detail["reaction_ms"] is None and detail["passed"] is True


def test_the_onset_helper():
    onset = cv_engine.gaze_reaction_onset
    assert onset([0.0, 0.01, 0.04, 0.08], [10.0, 20.0, 30.0, 40.0], 0.0, 1.0) == 30.0
    assert onset([0.0, 0.0], [10.0, 20.0], 0.0, 1.0) is None          # never moved
    assert onset([0.05], None, 0.0, 1.0) is None                       # no timing
    assert onset([0.0, 0.05], [10.0, 20.0], 0.0, -1.0) is None         # only away
    assert onset([0.0, 0.03, 0.08], [10.0, 20.0, 30.0], 0.0, 1.0, fraction=0.3) == 20.0


# ── server wiring (api/main.py) ────────────────────────────────────────────

def test_the_verify_route_passes_timing_and_frame_aspect(gaze_env, monkeypatch):  # noqa: F811
    driver, _ = gaze_env
    seen = {}

    def detail(landmarks, _x, _y, **timing):
        seen.update(timing, frames=len(landmarks))
        return {"passed": True, "counted": True, "reason": "pass", "baseline": (0.0, 0.0),
                "dx": 0.1, "dy": 0.0, "x_required": True, "y_required": False}

    monkeypatch.setattr(main.cv_engine, "gaze_check_detail", detail)
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone, dot_count=2)
    driver.reveal(phone, session_id, 0)
    timestamps, shown = timed_capture(session_id, 0, 6)
    response = driver.client.post(
        "/enroll/gaze-verify", headers=driver.headers(phone),
        json={"session_id": session_id, "index": 0, "frames": ["A"] * 6,
              "timestamps": timestamps, "target_shown_at": shown},
    )
    assert response.status_code == 200, response.json()
    assert response.json()["ok"] is True
    assert seen["frames"] == 6
    assert seen["timestamps"] == timestamps
    assert seen["target_shown_at"] == shown
    assert seen["frame_aspect"] == pytest.approx(1.0)  # the fixture's frames are square


def _timed_verify(driver, phone, session_id, timestamps, shown, frames=None):
    frames = len(timestamps) if frames is None else frames
    body = {"session_id": session_id, "index": 0, "frames": ["A"] * frames,
            "timestamps": timestamps}
    if shown is not None:
        body["target_shown_at"] = shown
    return driver.client.post(
        "/enroll/gaze-verify", headers=driver.headers(phone), json=body,
    )


def _shift(timestamps, shown, by):
    return [t + by for t in timestamps], shown + by


@pytest.mark.parametrize("case, reason", [
    ("missing", "missing_target_shown_at"),
    ("no_timestamps", "missing_frame_timestamps"),
    ("non_monotonic", "non_monotonic_frame_timestamps"),
    ("outside", "target_shown_outside_capture"),
    ("before_reveal", "target_shown_before_reveal"),
    ("future", "timestamp_in_future"),
    ("capture_before_reveal", "capture_started_before_reveal"),
])
def test_implausible_timing_fails_the_attempt_and_logs_why(
    gaze_env, caplog, case, reason,  # noqa: F811
):
    driver, _ = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone, dot_count=2)
    driver.reveal(phone, session_id, 0)
    timestamps, shown = timed_capture(session_id, 0, 6)
    skew = main.GAZE_CLOCK_SKEW_MS
    frames = None
    if case == "missing":
        shown = None
    elif case == "no_timestamps":
        timestamps, frames = [], 6
    elif case == "non_monotonic":
        timestamps[3] = timestamps[2]
    elif case == "outside":
        shown = timestamps[-1] + 1
    elif case == "before_reveal":
        shown = timestamps[0] - skew - 1000      # still inside the capture
        timestamps[0] = shown - 1
    elif case == "future":
        timestamps, shown = _shift(timestamps, shown, skew + 60_000)
    elif case == "capture_before_reveal":
        timestamps[0] = timestamps[1] - skew - 60_000    # a frame from long before

    with caplog.at_level("INFO", logger="deepshield.gaze"):
        response = _timed_verify(driver, phone, session_id, timestamps, shown, frames)

    assert response.status_code == 200, response.json()
    body = response.json()
    assert (body["ok"], body["detail"]) == (False, "invalid_timing")
    # A failed, counted attempt: sequence 1 ended, the next starts at dot 0.
    assert (body["sequence"], body["sequence_failed"], body["next_index"]) == (1, True, 0)
    session = sessions.SESSIONS[session_id]
    assert session["gaze_results"] == [None, None]
    assert sessions.gaze_sequence_number(session) == 2
    messages = [r.getMessage() for r in caplog.records]
    timing = [m for m in messages if m.startswith("GAZE_TIMING")]
    assert len(timing) == 1 and f"result=REJECTED reason={reason} " in timing[0]
    attempt = [m for m in messages if m.startswith("GAZE_ATTEMPT")]
    assert f"detail=invalid_timing target=" in attempt[0]
    assert f"gaze_reason={reason} " in attempt[0]


def test_an_upload_long_after_its_capture_is_stale(gaze_env, caplog):  # noqa: F811
    driver, _ = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone, dot_count=2)
    driver.reveal(phone, session_id, 0)
    # Reveal and capture both happened long ago; only the upload is now.
    earlier = main.GAZE_MAX_UPLOAD_DELAY_MS + main.GAZE_CLOCK_SKEW_MS + 1000
    sessions.SESSIONS[session_id]["gaze_revealed_at"][0] -= earlier
    timestamps, shown = timed_capture(session_id, 0, 6)
    with caplog.at_level("INFO", logger="deepshield.gaze"):
        body = _timed_verify(driver, phone, session_id, timestamps, shown).json()
    assert body["detail"] == "invalid_timing"
    assert any("reason=stale_upload" in r.getMessage() for r in caplog.records)


def test_a_plausible_capture_is_logged_with_its_clock_offsets(gaze_env, caplog):  # noqa: F811
    driver, _ = gaze_env
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone, dot_count=2)
    driver.reveal(phone, session_id, 0)
    timestamps, shown = timed_capture(session_id, 0, 6)
    with caplog.at_level("INFO", logger="deepshield.gaze"):
        assert _timed_verify(driver, phone, session_id, timestamps, shown).json()["ok"] is True
    (line,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith("GAZE_TIMING")]
    assert "result=OK reason=- frames=6 " in line
    assert "shown_after_reveal_ms=" in line and "upload_lag_ms=" in line


def test_the_timing_rules_directly():
    reveal, now = 1_000_000.0, 1_003_000.0
    ts = [reveal + 100 * i for i in range(6)]
    ok = dict(timestamps=ts, target_shown_at=ts[2] - 50, revealed_at_ms=reveal,
              now_ms=now, frame_count=6, skew_ms=3000)
    assert main.gaze_timing_rejection(**ok) is None
    # A client clock up to the skew behind or ahead of the server still passes.
    for by in (-2900, 2900):
        moved = [t + by for t in ts]
        assert main.gaze_timing_rejection(
            **{**ok, "timestamps": moved, "target_shown_at": moved[2] - 50},
        ) is None
    assert main.gaze_timing_rejection(**{**ok, "revealed_at_ms": None}) == "target_never_revealed"
    long = [reveal + 2500 * i for i in range(6)]
    assert main.gaze_timing_rejection(
        **{**ok, "timestamps": long, "target_shown_at": long[2], "now_ms": long[-1]},
    ) == "capture_too_long"


def test_a_turned_face_does_not_use_up_a_sequence_and_asks_to_face_the_camera(
    gaze_env, monkeypatch,  # noqa: F811
):
    driver, _ = gaze_env
    monkeypatch.setattr(
        main.cv_engine, "gaze_check_detail",
        lambda _l, _x, _y, **_t: {"passed": False, "counted": False, "reason": "face_not_frontal",
                                  "baseline": None, "dx": None, "dy": None,
                                  "x_required": None, "y_required": None},
    )
    phone = driver.enrolled_user()
    session_id = driver.challenge(phone, dot_count=2)
    first = driver.step(phone, session_id, 0, "A")
    assert (first["ok"], first["detail"]) == (False, "face_the_camera")
    assert (first["sequence"], first["sequence_failed"], first["next_index"]) == (1, False, 0)
    assert first["sequences_remaining"] == sessions.GAZE_JOIN_MAX_SEQUENCES
    # Again and again, more often than there are sequences: never exhausts them.
    for _ in range(6):
        result = driver.step(phone, session_id, 0, "A")
        assert result["detail"] == "face_the_camera"
        assert result["session_dead"] is False
        assert (result["sequence"], result["sequences_remaining"]) == (1, 2)
    session = sessions.SESSIONS[session_id]
    assert sessions.gaze_sequence_number(session) == 1
    assert session["gaze_dot_tries"][0] == 7       # each try showed a new target
