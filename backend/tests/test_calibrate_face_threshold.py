import sys
from datetime import timedelta
from pathlib import Path

import pytest

import api.main as main

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import calibrate_face_threshold as cal  # noqa: E402


def test_constants_mirror_the_api():
    assert cal.MEDIAPIPE_BOX_ENCODER_SINCE == main.MEDIAPIPE_BOX_ENCODER_SINCE
    assert cal.CURRENT_THRESHOLD == main.JOIN_FACE_MATCH_THRESHOLD
    assert cal.REPORT_THRESHOLDS == [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]


def test_csv_values_become_distances_deduped_split_and_censored(tmp_path):
    path = tmp_path / "v.csv"
    path.write_text(
        "trial_label,room_id,member_id,face_match_value\n"
        ",R,a,0.5\n"          # distance 0.30
        ",R,a,0.5\n"          # same value again: not a new sample
        ",R,a,\n"             # unavailable
        ",R,a,0.0\n"          # censored: distance >= 0.60
        "impostor-x,R,b,0.25\n",
        encoding="utf-8",
    )
    genuine, impostor, notes = cal.read_csv_samples([path])
    assert [round(s["distance"], 4) for s in genuine] == [0.3, 0.6]
    assert [s["censored"] for s in genuine] == [False, True]
    assert [round(s["distance"], 4) for s in impostor] == [0.45]
    assert notes == []


def test_an_old_csv_layout_is_skipped_with_a_note(tmp_path):
    path = tmp_path / "old.csv"
    path.write_text("status,behavioral_value\nverified,0.9\n", encoding="utf-8")
    genuine, impostor, notes = cal.read_csv_samples([path])
    assert (genuine, impostor) == ([], [])
    assert "older layout" in notes[0]


def test_log_lines_give_genuine_distances_and_flag_legacy_templates(tmp_path):
    path = tmp_path / "server.log"
    path.write_text(
        "x JOIN_VERIFY session=a result=PASS detail=ok join_distance=0.3100 "
        "max_enrolled_distance=0.4000 threshold=0.60 template_encoder=mediapipe_box\n"
        "x GAZE_IDENTITY session=a index=0 attempt=1/5 attempt_passed=True status=matched "
        "sampled=3 face_jumps=0 max_enrolled_distance=0.5200 max_step_distance=N/A "
        "threshold=0.60 template_encoder=predates_mediapipe_box\n"
        "x JOIN_VERIFY session=b result=FAIL detail=no_face_detected join_distance=N/A\n",
        encoding="utf-8",
    )
    genuine, notes = cal.read_log_samples([path])
    assert [(s["distance"], s["source"], s["legacy"]) for s in genuine] == [
        (0.31, "log:JOIN_VERIFY", False),
        (0.52, "log:GAZE_IDENTITY", True),
    ]
    assert notes == ["server.log: 2 identity distance lines"]


def test_rates_treat_censored_samples_as_a_range():
    genuine = [cal.sample(0.3, "t"), cal.sample(0.6, "t", censored=True)]
    impostor = [cal.sample(0.5, "t"), cal.sample(0.9, "t")]
    at_060 = cal.rates(genuine, impostor, 0.60)
    assert (at_060["frr"], at_060["frr_max"], at_060["far"]) == (0.5, 0.5, 0.5)
    at_070 = cal.rates(genuine, impostor, 0.70)
    assert (at_070["frr"], at_070["frr_max"]) == (0.0, 0.5)
    assert at_070["censored_unknown"] == 1


def test_eer_sits_between_separated_distributions():
    genuine = [cal.sample(d, "t") for d in (0.2, 0.25, 0.3)]
    impostor = [cal.sample(d, "t") for d in (0.7, 0.8, 0.9)]
    eer = cal.equal_error_rate(genuine, impostor)
    assert eer["eer"] == 0.0
    assert 0.3 < eer["threshold"] <= 0.7
    assert cal.equal_error_rate(genuine, []) is None


def test_upper_bound_and_verdict():
    assert cal.upper_bound_95(0, 300) == pytest.approx(0.01)
    assert 0.1 < cal.upper_bound_95(5, 50) < 0.25
    assert cal.sample_size_verdict(500, 40) == ("usable as a first estimate", [])
    verdict, problems = cal.sample_size_verdict(12, 3)
    assert verdict == "too small to trust" and len(problems) == 2


def test_template_status_prefers_the_marker_then_the_date():
    since = cal.MEDIAPIPE_BOX_ENCODER_SINCE
    marker = {"box_source": "mediapipe_face_mesh"}
    assert cal.template_status({"face_encoding_provenance": marker}) == "current"
    old = {"identity_verification": {"verified_at": since - timedelta(days=1)}}
    assert cal.template_status(old) == "legacy"
    naive_new = {"identity_verification": {
        "verified_at": (since + timedelta(days=1)).replace(tzinfo=None)}}
    assert cal.template_status(naive_new) == "current"
    assert cal.template_status({"identity_verification": {"verified_at": None}}) == "unknown"


def test_impostor_pairs_are_every_pair_of_different_users():
    templates = [
        {"member_id": "a", "face_encoding": [0.0] * 128, "status": "current"},
        {"member_id": "b", "face_encoding": [0.1] * 128, "status": "current"},
        {"member_id": "c", "face_encoding": [0.0] * 128, "status": "legacy"},
    ]
    pairs = cal.impostor_pairs(templates)
    assert len(pairs) == 3
    assert pairs[0]["distance"] == pytest.approx(0.1 * 128 ** 0.5)
    assert [p["legacy"] for p in pairs] == [False, True, True]


def test_report_runs_end_to_end_without_a_database(tmp_path):
    log = tmp_path / "server.log"
    log.write_text(
        "x JOIN_VERIFY join_distance=0.3000 template_encoder=mediapipe_box\n",
        encoding="utf-8",
    )
    cal.main(["--no-db", "--csv", str(tmp_path / "none.csv"), "--log", str(log),
              "--out", str(tmp_path / "out")])
    report = (tmp_path / "out" / "face_threshold_calibration.md").read_text(encoding="utf-8")
    assert "too small to trust" in report
    assert "| 0.60 |" in report
    assert (tmp_path / "out" / "face_threshold_calibration.png").stat().st_size > 0


def test_zero_false_accept_is_the_closest_impostor_and_its_frr():
    genuine = [cal.sample(d, "t") for d in (0.2, 0.3, 0.45)]
    impostor = [cal.sample(d, "t") for d in (0.4, 0.7)]
    point = cal.zero_false_accept(genuine, impostor)
    assert point["threshold"] == 0.4
    assert cal.rates(genuine, impostor, point["threshold"])["false_accepts"] == 0
    assert point["frr"] == pytest.approx(1 / 3) and point["false_rejects"] == 1
    assert cal.zero_false_accept(genuine, []) is None


def test_genuine_samples_are_counted_by_distinct_template(tmp_path):
    log = tmp_path / "server.log"
    log.write_text(
        "x GAZE_IDENTITY max_enrolled_distance=0.2 template_verified_at=2026-11-30T10:17:06+00:00\n"
        "x JOIN_VERIFY join_distance=0.3 template_verified_at=2026-11-30T10:17:06+00:00\n"
        "x JOIN_VERIFY join_distance=0.3 template_verified_at=2026-11-30T10:16:11+00:00\n"
        "x JOIN_VERIFY join_distance=0.4 template_verified_at=-\n",
        encoding="utf-8",
    )
    genuine, _notes = cal.read_log_samples([log])
    assert cal.distinct_templates(genuine) == (2, 1)
