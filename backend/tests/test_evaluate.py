"""scripts/evaluate.py on small synthetic CSVs. Every expected number below
is worked out by hand from the rows written in the test itself."""
import csv
import importlib.util
from pathlib import Path

import pytest

import calibration_log
import escalation

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate.py"
_spec = importlib.util.spec_from_file_location("evaluate", SCRIPT)
evaluate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluate)

GENUINE = [0.30, 0.35, 0.40, 0.45, 0.55, 0.62]
IMPOSTOR = [0.50, 0.58, 0.65, 0.70, 0.80]


def _frame(source, distance, trial, ms="100.0", reason="match", prompt=""):
    return {
        "timestamp": "2026-11-27T10:00:00.000Z", "user_id": "mid-eval-0001",
        "source": source, "face_distance": "" if distance is None else f"{distance:.4f}",
        "face_count": "1" if distance is not None else "0", "reason": reason,
        "scoring_ms": ms, "prompt": prompt, "result": "", "trial": trial,
    }


def _result(source, prompt, result, trial):
    return {
        "timestamp": "2026-11-27T10:00:01.000Z", "user_id": "mid-eval-0001",
        "source": source, "face_distance": "", "face_count": "", "reason": "",
        "scoring_ms": "", "prompt": prompt, "result": result, "trial": trial,
    }


def _write(path, rows, columns=calibration_log.COLUMNS):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


@pytest.fixture()
def synthetic(tmp_path):
    rows = (
        [_frame("monitor", d, "genuine", ms=str(10 * (k + 1))) for k, d in enumerate(GENUINE)]
        + [_frame("join", d, "impostor:ananya", ms="200.0") for d in IMPOSTOR]
        # No face: no distance, still a scoring_ms row.
        + [_frame("monitor", None, "genuine", ms="5.0", reason="no_face")]
        # A labelled condition, not genuine/impostor: excluded from FAR/FRR.
        + [_frame("challenge", 0.33, "occlusion", ms="150.0", prompt="cover_mouth")]
        # Unlabelled.
        + [_frame("monitor", 0.20, "", ms="1.0")]
        + [
            _result("join", "cover_mouth", "passed", "genuine"),
            _result("join", "cover_mouth", "action_failed", "genuine"),
            _result("join", "cover_mouth", "passed", "genuine"),
            _result("challenge_result", "cover_mouth", "face_mismatch", "impostor:ananya"),
            _result("challenge_result", "cover_left_eye", "timeout", "genuine"),
            _result("challenge_result", "cover_left_eye", "debug_passed", "genuine"),
        ]
    )
    return _write(tmp_path / "log.csv", rows)


def test_threshold_grid():
    assert evaluate.THRESHOLDS[0] == 0.40 and evaluate.THRESHOLDS[-1] == 0.70
    assert len(evaluate.THRESHOLDS) == 16
    assert all(round(b - a, 4) == 0.02 for a, b in zip(evaluate.THRESHOLDS, evaluate.THRESHOLDS[1:]))


def test_distance_sets_split_by_trial(synthetic):
    genuine, impostor, unlabelled = evaluate.distance_sets(evaluate.load_rows(synthetic))
    assert genuine == GENUINE
    assert impostor == IMPOSTOR
    assert unlabelled == 2          # the "occlusion" and the unlabelled frame


@pytest.mark.parametrize("t,far,frr", [
    (0.40, 0 / 5, 3 / 6),
    (0.50, 1 / 5, 2 / 6),            # 0.50 itself is accepted (distance <= t)
    (0.60, 2 / 5, 1 / 6),
    (0.70, 4 / 5, 0 / 6),
])
def test_far_frr_by_hand(t, far, frr):
    assert evaluate.far_frr(GENUINE, IMPOSTOR, t) == (pytest.approx(far), pytest.approx(frr))


def test_far_frr_without_data_is_none():
    assert evaluate.far_frr([], [], 0.5) == (None, None)


def test_equal_error_rate_by_hand():
    # |FAR - FRR| is smallest (1/5 vs 1/6) from 0.55 up to just below 0.58;
    # ties take the lowest threshold.
    eer = evaluate.equal_error_rate(GENUINE, IMPOSTOR)
    assert eer["threshold"] == pytest.approx(0.55)
    assert eer["far"] == pytest.approx(1 / 5)
    assert eer["frr"] == pytest.approx(1 / 6)
    assert eer["eer"] == pytest.approx((1 / 5 + 1 / 6) / 2)
    assert evaluate.equal_error_rate(GENUINE, []) is None


def test_current_thresholds_come_from_escalation():
    assert dict(evaluate.CURRENT) == {
        "MATCH_DISTANCE": escalation.MATCH_DISTANCE,
        "MISMATCH_DISTANCE": escalation.MISMATCH_DISTANCE,
    }


def test_challenge_table(synthetic):
    table = {(r["prompt"], r["source"], r["trial"]): r
             for r in evaluate.challenge_table(evaluate.load_rows(synthetic))}
    join = table[("cover_mouth", "join", "genuine")]
    assert (join["passed"], join["n"]) == (2, 3)
    assert join["rate"] == pytest.approx(2 / 3)
    assert join["details"] == {"passed": 2, "action_failed": 1}

    impostor = table[("cover_mouth", "in-call", "impostor:ananya")]
    assert (impostor["passed"], impostor["n"], impostor["rate"]) == (0, 1, 0.0)

    eye = table[("cover_left_eye", "in-call", "genuine")]
    assert (eye["n"], eye["debug"], eye["details"]) == (1, 1, {"timeout": 1})
    assert len(table) == 3


def test_scoring_stats(synthetic):
    stats = evaluate.scoring_stats(evaluate.load_rows(synthetic))
    # monitor: 10,20,30,40,50,60 (genuine) + 5 (no face) + 1 (unlabelled)
    monitor = stats["monitor"]
    assert monitor["n"] == 8
    assert monitor["median"] == pytest.approx((20 + 30) / 2)
    assert monitor["p95"] == 60.0                 # ceil(0.95 * 8) = 8th of 8
    assert monitor["max"] == 60.0
    assert stats["join"] == {"n": 5, "median": 200.0, "p95": 200.0, "max": 200.0}
    assert stats["challenge"]["n"] == 1
    assert "challenge_result" not in stats        # result rows carry no timing


def test_percentile_is_an_observed_value():
    values = [float(v) for v in range(1, 21)]     # 1..20
    assert evaluate.percentile_nearest_rank(values, 95) == 19.0
    assert evaluate.percentile_nearest_rank([7.0], 95) == 7.0


def test_writes_results_and_charts(synthetic, tmp_path):
    out = tmp_path / "results"
    summary = evaluate.evaluate(synthetic, out, generated_at="2026-11-27 10:00 UTC")
    assert summary["rows"] == 20
    text = (out / "results.md").read_text(encoding="utf-8")

    pytest.importorskip("matplotlib")
    for png in ("distance_histogram.png", "far_frr.png"):
        data = (out / png).read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) > 1000

    # Row counts beside the numbers.
    assert "| All rows | 20 |" in text
    assert "| Genuine frames with a face distance (`trial` = `genuine`) | 6 |" in text
    assert "| Impostor frames with a face distance (`trial` = `impostor` / `impostor:*`) | 5 |" in text
    assert "| `MATCH_DISTANCE` | 0.50 | 20.0% (1 of 5) | 33.3% (2 of 6) |" in text
    assert "| `MISMATCH_DISTANCE` | 0.60 | 40.0% (2 of 5) | 16.7% (1 of 6) |" in text
    assert "| 0.40 | 0.0% | 0 / 5 | 50.0% | 3 / 6 |" in text
    assert "EER 18.3% at threshold 0.5500" in text
    assert "| `cover_mouth` | join | genuine | 2 | 3 | 66.7% | action_failed 1, passed 2 | 0 |" in text
    assert "| `monitor` | 8 | 25.0 | 60.0 | 60.0 |" in text
    assert "![FAR and FRR by threshold](far_frr.png)" in text


def test_empty_log_reports_no_data_and_draws_nothing(tmp_path):
    path = _write(tmp_path / "empty.csv", [])
    out = tmp_path / "out"
    (out).mkdir()
    (out / "far_frr.png").write_bytes(b"stale chart from an old data set")
    summary = evaluate.evaluate(path, out)
    text = (out / "results.md").read_text(encoding="utf-8")
    assert summary["rows"] == 0
    assert not (out / "far_frr.png").exists()
    assert not (out / "distance_histogram.png").exists()
    assert "no data: needs both genuine and impostor frames" in text
    assert "no data: no result rows." in text
    assert "no data: no frame rows with `scoring_ms`." in text
    assert "| 0.50 | no data | no data | no data | no data |" in text


def test_genuine_only_has_no_far_and_no_curve(tmp_path):
    path = _write(tmp_path / "g.csv", [_frame("monitor", d, "genuine") for d in GENUINE])
    summary = evaluate.evaluate(path, tmp_path / "out")
    assert summary["eer"] is None
    assert summary["charts"]["far_frr"] is False
    text = (tmp_path / "out" / "results.md").read_text(encoding="utf-8")
    assert "| 0.50 | no data | no data | 33.3% | 2 / 6 |" in text


def test_old_seven_column_log_is_readable(tmp_path):
    old_columns = calibration_log.COLUMNS[:7]
    path = _write(tmp_path / "old.csv", [_frame("monitor", 0.4, "genuine")], columns=old_columns)
    rows = evaluate.load_rows(path)
    assert rows[0].get("trial", "") == ""
    genuine, impostor, unlabelled = evaluate.distance_sets(rows)
    assert (genuine, impostor, unlabelled) == ([], [], 1)
    assert evaluate.scoring_stats(rows)["monitor"]["n"] == 1


def test_cli(synthetic, tmp_path, capsys):
    assert evaluate.main([str(synthetic), "--out", str(tmp_path / "cli")]) == 0
    assert (tmp_path / "cli" / "results.md").exists()
    assert "20 rows" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        evaluate.main([str(tmp_path / "missing.csv"), "--out", str(tmp_path / "x")])
