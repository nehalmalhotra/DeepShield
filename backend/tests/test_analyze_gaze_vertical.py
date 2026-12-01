import argparse
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_gaze_vertical as vertical  # noqa: E402


def line(target, dy, reason="pass", peak_up=None, peak_down=None, reaction="250",
         calibration=None):
    peak_up = max(0.0, -dy) if peak_up is None else peak_up
    peak_down = max(0.0, dy) if peak_down is None else peak_down
    return (
        "2026-12-01 12:00:00,000 INFO deepshield.gaze GAZE_ATTEMPT session=aaaa1111 "
        f"index=0 attempt=1/unlimited result=PASS detail=x target={target} "
        f"gaze_passed=True gaze_reason={reason} dx=0.1000 dy=0.0100 "
        f"dy_signed={dy:.4f} dy_peak_up={peak_up:.4f} dy_peak_down={peak_down:.4f} "
        f"x_required=True y_required=False reaction_ms={reaction} reaction_axis=x "
        "min_reaction_ms=120 frames=27 baseline_frame_count=5 target_frame_count=21 "
        "vertical_mode=shadow "
        + ("" if calibration is None else f"calibration={calibration} ")
        + "dead_reason=-"
    )


LEGACY = (
    "2026-11-29 21:19:03,503 INFO deepshield.gaze GAZE_ATTEMPT session=939ff8f8 index=0 "
    "attempt=1/unlimited result=FAIL detail=x gaze_passed=False gaze_reason=no_x_movement "
    "dx=0.0575 dy=0.1072 x_required=True y_required=False frames=10 dead_reason=-"
)


def args(**overrides):
    values = dict(all_judged=False, calibration_only=False, min_samples=3, min_correct_sign=0.95,
                  min_genuine_pass=0.9, max_noise_pass=0.05)
    values.update(overrides)
    return argparse.Namespace(**values)


def clean_lines():
    lines = []
    for dy in (-0.06, -0.05, -0.07):
        lines += [line("(0.0,-1.0)", dy), line("(1.0,-1.0)", dy)]
    for dy in (0.05, 0.06, 0.08):
        lines += [line("(0.0,1.0)", dy), line("(-1.0,1.0)", dy)]
    for dy in (-0.01, 0.0, 0.012):
        lines.append(line("(1.0,0.0)", dy))
    return lines


def test_parse_groups_targets_and_skips_legacy_lines():
    rows, legacy = vertical.parse(clean_lines() + [LEGACY])
    assert legacy == 1
    assert [sum(r["group"] == g for r in rows) for g in vertical.GROUPS] == [6, 6, 3]
    first = rows[0]
    assert first["target"] == (0.0, -1.0) and first["straight"] is True
    assert first["reaction_ms"] == 250.0 and first["target_frames"] == 21.0


def test_a_clean_dataset_is_justified_and_reports_the_separating_threshold():
    rows, legacy = vertical.parse(clean_lines())
    out = io.StringIO()
    assert vertical.report(rows, legacy, 0.03, args(), out=out) == "JUSTIFIED"
    text = out.getvalue()
    assert "up    100.0% of 6" in text
    assert "down vs horizontal-only: separates cleanly for any threshold above 0.0120" in text
    assert "up vs horizontal-only: separates cleanly for any threshold above 0.0100" in text


def test_wrong_signs_and_noise_make_it_not_justified():
    lines = clean_lines() + [line("(0.0,1.0)", -0.02)]          # a down read as up
    lines.append(line("(-1.0,0.0)", 0.0, peak_up=0.05, peak_down=0.04))   # noisy
    rows, legacy = vertical.parse(lines)
    result = vertical.analyze(rows, 0.03, args())
    assert result["correct_down"] == 6 / 7
    assert result["sep_down"][2] is False                   # no clean separation
    label, reasons = vertical.verdict(result, args())
    assert label == "NOT JUSTIFIED"
    assert any("correct sign" in r for r in reasons)
    assert any("from noise" in r for r in reasons)


def test_too_few_samples_is_not_enough_data():
    rows, _ = vertical.parse(clean_lines())
    label, reasons = vertical.verdict(vertical.analyze(rows, 0.03, args(min_samples=20)),
                                      args(min_samples=20))
    assert label == "NOT ENOUGH DATA" and "shadow" in reasons[0]


def test_attempts_whose_horizontal_part_failed_are_dropped_by_default():
    lines = clean_lines() + [line("(1.0,1.0)", -0.2, reason="no_x_movement")]
    rows, legacy = vertical.parse(lines)
    assert vertical.report(rows, legacy, 0.03, args(), out=io.StringIO()) == "JUSTIFIED"
    assert vertical.report(rows, legacy, 0.03, args(all_judged=True),
                           out=io.StringIO()) == "NOT JUSTIFIED"


def test_separating_threshold_without_a_clean_split_minimises_errors():
    threshold, errors, perfect = vertical.separating_threshold([0.05, 0.06, 0.01], [0.0, 0.02])
    assert (threshold, errors, perfect) == (0.01, 1, False)   # smallest of the ties


def test_calibration_only_keeps_only_calibration_runs():
    calibration = [line(t, dy, calibration="true") for t, dy in (
        ("(0.0,-1.0)", -0.06), ("(0.0,1.0)", 0.05), ("(-1.0,0.0)", 0.0), ("(1.0,0.0)", 0.01),
    )]
    normal = [line("(1.0,1.0)", -0.3, calibration="false"), line("(0.0,1.0)", -0.2)]
    rows, _ = vertical.parse(calibration + normal)
    assert [r["calibration"] for r in rows] == [True] * 4 + [False, False]
    out = io.StringIO()
    vertical.report(rows, 0, 0.03, args(calibration_only=True, min_samples=1), out=out)
    text = out.getvalue()
    assert "calibration runs only: 4 attempts from 1 run(s)" in text
    assert "up    100.0% of 1" in text and "down  100.0% of 1" in text

