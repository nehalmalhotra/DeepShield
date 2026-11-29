import io
import sys
from pathlib import Path

import cv_engine

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import gaze_dx_distribution as dist  # noqa: E402


ATTEMPT_LINES = [
    "2026-11-29 12:00:00,000 INFO deepshield.gaze GAZE_ATTEMPT session=aaaa1111 index=0 "
    "attempt=1/5 result=FAIL detail=Gaze_did_not_track_to_target gaze_passed=False "
    "gaze_reason=no_x_movement dx=0.0390 dy=0.0100 x_required=True y_required=False "
    "frames=10 identity=matched max_enrolled_distance=0.3000 max_step_distance=N/A "
    "test_mode=False dead_reason=-",
    "2026-11-29 12:00:05,000 INFO deepshield.gaze GAZE_ATTEMPT session=aaaa1111 index=0 "
    "attempt=2/5 result=PASS detail=Gaze_tracked_to_target gaze_passed=True "
    "gaze_reason=pass dx=0.1200 dy=0.0100 x_required=True y_required=False "
    "frames=10 identity=matched max_enrolled_distance=0.3000 max_step_distance=N/A "
    "test_mode=False dead_reason=-",
    # Gaze passed but the face did not: still a gaze PASS for this report.
    "2026-11-29 12:00:09,000 INFO deepshield.gaze GAZE_ATTEMPT session=aaaa1111 index=1 "
    "attempt=1/5 result=FAIL detail=face_mismatch gaze_passed=True gaze_reason=pass "
    "dx=0.0100 dy=0.0400 x_required=False y_required=True frames=10 identity=face_mismatch "
    "max_enrolled_distance=0.9000 max_step_distance=N/A test_mode=False dead_reason=face_mismatch",
    # Refused before evaluation: ignored.
    "2026-11-29 12:00:10,000 INFO deepshield.gaze GAZE_ATTEMPT session=aaaa1111 index=1 "
    "attempt=-/5 result=FAIL detail=gaze_session_dead gaze_passed=N/A gaze_reason=N/A "
    "dx=N/A dy=N/A x_required=N/A y_required=N/A frames=10 identity=N/A "
    "max_enrolled_distance=N/A max_step_distance=N/A test_mode=False dead_reason=face_mismatch",
]

DEBUG_LINE = (
    "GAZE[1] baseline=(0.0100,0.0200) target=(-1.0000,0.0000) dx=0.0450 dy=0.0100 "
    "GAZE_MOVEMENT_MIN_X=0.04 GAZE_MOVEMENT_MIN_Y=0.03 tolerance=0.35 "
    "x_required=True y_required=False reason=no_x_movement dx=0.0350 dy=0.0100"
)


def test_minimums_come_from_cv_engine():
    assert dist.MIN_X == cv_engine.GAZE_MOVEMENT_MIN_X
    assert dist.MIN_Y == cv_engine.GAZE_MOVEMENT_MIN_Y


def test_parses_attempt_lines_by_gaze_decision():
    rows, attempts = dist.parse(ATTEMPT_LINES)
    assert [(r["passed"], r["dx"], r["dy"]) for r in rows] == [
        (False, 0.039, 0.01), (True, 0.12, 0.01), (True, 0.01, 0.04),
    ]
    assert attempts == {("aaaa1111", "0"): 2, ("aaaa1111", "1"): 1}


def test_parses_debug_lines_and_format_filter():
    rows, _ = dist.parse(ATTEMPT_LINES + [DEBUG_LINE], fmt="debug")
    assert [(r["passed"], r["dx"]) for r in rows] == [(False, 0.035)]


def test_report_counts_near_misses_on_the_required_axis():
    rows, attempts = dist.parse(ATTEMPT_LINES + [DEBUG_LINE])
    out = io.StringIO()
    dist.report(rows, attempts, out)
    text = out.getvalue()
    assert "gaze evaluations: 4 (pass 2, fail 2)" in text
    # Both x fails (0.039, 0.035) sit in the near-miss bands below 0.04.
    assert "fails with 0.036 <= dx < 0.04: 1" in text
    assert "fails with 0.032 <= dx < 0.04: 2" in text
    assert "fails with 0.028 <= dx < 0.04: 2" in text


def test_reads_powershell_utf16_and_utf8_bom_captures(tmp_path):
    text = "\n".join(ATTEMPT_LINES) + "\n"
    for name, data in (
        ("ps51.log", "\ufeff".encode("utf-16-le") + text.encode("utf-16-le")),
        ("ps7.log", b"\xef\xbb\xbf" + text.encode("utf-8")),
        ("plain.log", text.encode("utf-8")),
    ):
        path = tmp_path / name
        path.write_bytes(data)
        rows, _ = dist.parse(dist.read_log_lines(path))
        assert len(rows) == 3, name


def test_backend_logs_directory_is_gitignored():
    import shutil
    import subprocess

    import pytest

    if shutil.which("git") is None:
        pytest.skip("git not available")
    backend = Path(__file__).resolve().parents[1]
    for path in ("logs/server.log", "logs/verification_results.csv"):
        result = subprocess.run(
            ["git", "check-ignore", "-q", path], cwd=backend, capture_output=True,
        )
        if result.returncode == 128:
            pytest.skip("not a git checkout")
        assert result.returncode == 0, f"backend/{path} must stay gitignored"
