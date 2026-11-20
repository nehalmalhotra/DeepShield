"""CALIBRATION_LOG=1: one CSV row per scored frame, stable columns, no images.

Every test writes to a tmp_path file; the encoder is mocked (no real faces).
"""
import csv
import re
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import api.main as main
import calibration_log
import escalation
import sessions
from _helpers import BASELINE, FRAME, encoding_at_distance, patch_encoder
from auth_jwt import issue_token

DOC = Path(__file__).resolve().parents[2] / "docs" / "calibration-log.md"
GITIGNORE = Path(__file__).resolve().parents[2] / ".gitignore"
PHONE = "9666600061"


@pytest.fixture()
def log_file(tmp_path, monkeypatch):
    path = tmp_path / "cal.csv"
    monkeypatch.setenv("CALIBRATION_LOG", "1")
    monkeypatch.setenv("CALIBRATION_LOG_PATH", str(path))
    monkeypatch.delenv("DEBUG_METRICS", raising=False)
    main.CALL_TOKENS.clear()
    yield path
    main.CALL_TOKENS.clear()


def _rows(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.reader(fh))


# ── The flag ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("value", [None, "0", "", "true", "yes"])
def test_off_unless_exactly_1(value, tmp_path, monkeypatch):
    path = tmp_path / "cal.csv"
    monkeypatch.setenv("CALIBRATION_LOG_PATH", str(path))
    if value is None:
        monkeypatch.delenv("CALIBRATION_LOG", raising=False)
    else:
        monkeypatch.setenv("CALIBRATION_LOG", value)
    calibration_log.log_score("monitor", "mid", {"score": 1.0, "signals": {}})
    assert not path.exists()


def test_independent_of_debug_metrics(tmp_path, monkeypatch):
    path = tmp_path / "cal.csv"
    monkeypatch.setenv("CALIBRATION_LOG_PATH", str(path))
    monkeypatch.setenv("DEBUG_METRICS", "1")
    monkeypatch.delenv("CALIBRATION_LOG", raising=False)
    calibration_log.log_score("monitor", "mid", {"score": 1.0, "signals": {}})
    assert not path.exists()

    monkeypatch.setenv("DEBUG_METRICS", "0")
    monkeypatch.setenv("CALIBRATION_LOG", "1")
    calibration_log.log_score("monitor", "mid", {"score": 1.0, "signals": {}})
    assert path.exists()


def test_default_location_is_gitignored():
    rel = calibration_log.DEFAULT_PATH.relative_to(GITIGNORE.parent).as_posix()
    assert rel.startswith("backend/calibration/")
    lines = GITIGNORE.read_text(encoding="utf-8").splitlines()
    assert "backend/calibration/" in lines


# ── Row format ──────────────────────────────────────────────────────────────

def test_columns_are_the_published_contract():
    assert calibration_log.COLUMNS == (
        "timestamp", "user_id", "source", "face_distance",
        "face_count", "reason", "scoring_ms",
    )


def test_doc_lists_every_column_in_order():
    text = DOC.read_text(encoding="utf-8")
    documented = re.findall(r"^\| (\d+) \| `([a-z_]+)` \|", text, re.MULTILINE)
    assert [name for _, name in documented] == list(calibration_log.COLUMNS)
    assert [int(n) for n, _ in documented] == list(range(1, len(calibration_log.COLUMNS) + 1))
    for source in calibration_log.SOURCES:
        assert f"`{source}`" in text


def test_row_formatting():
    when = datetime(2026, 11, 16, 9, 30, 12, 345678, tzinfo=timezone.utc)
    result = {"score": 0.9, "elapsed_ms": 123.456,
              "signals": {"face_distance": 0.41234, "face_count": 1, "reason": "match"}}
    assert calibration_log.row_for("monitor", "abc123def456", result, now=when) == [
        "2026-11-16T09:30:12.345Z", "abc123def456", "monitor", "0.4123", "1", "match", "123.5",
    ]


def test_missing_values_are_empty_cells():
    result = {"score": None, "elapsed_ms": 0.04,
              "signals": {"face_distance": None, "face_count": None, "reason": "no_baseline"}}
    row = calibration_log.row_for("join", None, result)
    assert row[1:] == ["", "join", "", "", "no_baseline", "0.0"]


def test_unknown_source_is_rejected():
    with pytest.raises(ValueError):
        calibration_log.row_for("enroll", "x", {"signals": {}})


def test_header_once_then_appends(log_file):
    for _ in range(3):
        calibration_log.log_score("monitor", "mid", {"elapsed_ms": 1.0, "signals": {"reason": "no_face", "face_count": 0}})
    rows = _rows(log_file)
    assert rows[0] == list(calibration_log.COLUMNS)
    assert len(rows) == 4
    assert all(len(r) == len(calibration_log.COLUMNS) for r in rows)


# ── End to end: each source writes its rows ─────────────────────────────────

def test_monitor_frames_are_logged_without_images(log_file, monkeypatch):
    patch_encoder(monkeypatch, encoding_at_distance(0.3))
    main.CALL_TOKENS["cal-token"] = {
        "phone": PHONE, "member_id": "mid-cal-0001", "name": "Fay", "room_id": None,
        "created": main.time.time(), "baseline": BASELINE,
        "tracker": main.EscalationTracker(),
        "challenge_prompt": None, "challenge_started_at": None, "revoked": False,
    }
    with TestClient(main.app).websocket_connect("/call/monitor?token=cal-token") as ws:
        ws.receive_json()
        for _ in range(2):
            ws.send_json({"type": "frame", "frame": FRAME})
            ws.receive_json()

    rows = _rows(log_file)[1:]
    assert len(rows) == 2
    for row in rows:
        assert row[1:3] == ["mid-cal-0001", "monitor"]
        assert float(row[3]) == pytest.approx(0.3)
        assert row[4:6] == ["1", "match"]
        assert float(row[6]) >= 0
    raw = log_file.read_text(encoding="utf-8")
    assert "base64" not in raw and FRAME[30:60] not in raw
    assert PHONE not in raw


def test_debug_scored_frames_are_not_logged(log_file, monkeypatch):
    monkeypatch.setenv("DEBUG_METRICS", "1")
    patch_encoder(monkeypatch)
    main.CALL_TOKENS["cal-token"] = {
        "phone": PHONE, "member_id": "mid-cal-0001", "name": "Fay", "room_id": None,
        "created": main.time.time(), "baseline": BASELINE,
        "tracker": main.EscalationTracker(),
        "challenge_prompt": None, "challenge_started_at": None, "revoked": False,
    }
    with TestClient(main.app).websocket_connect("/call/monitor?token=cal-token") as ws:
        ws.receive_json()
        ws.send_json({"type": "frame", "frame": FRAME, "debug_score": 0.9})
        ws.receive_json()
    assert not log_file.exists()


def test_join_frames_are_logged(log_file, monkeypatch):
    fields = {"name": "Gus", "face_encoding": list(BASELINE), "member_id": "mid-cal-join1"}
    if main.users_collection.find_one({"phone": PHONE}) is None:
        main.users_collection.insert_one({"phone": PHONE, **fields})
    else:
        main.users_collection.update_one({"phone": PHONE}, {"$set": fields})
    session_id, session = sessions.create_gaze_session(phone=PHONE, dot_count=2)
    for i in range(2):
        sessions.record_gaze_result(session, i, True)
    patch_encoder(monkeypatch, encoding_at_distance(0.2))

    response = TestClient(main.app).post(
        "/call/join-verify",
        headers={"Authorization": f"Bearer {issue_token(PHONE, 'Gus')}"},
        json={"frames": [FRAME] * 3, "gaze_session_id": session_id},
    )
    assert response.json()["ok"] is True

    rows = _rows(log_file)[1:]
    assert [r[1:3] for r in rows] == [["mid-cal-join1", "join"]] * 3


def test_challenge_frames_are_logged(log_file, monkeypatch):
    monkeypatch.setattr(main.cv_engine, "extract_landmarks", lambda frame: object())
    monkeypatch.setattr(main.cv_engine, "validate_prompt", lambda p, s, timestamps=None: True)
    patch_encoder(monkeypatch, encoding_at_distance(0.2))

    assert main._evaluate_challenge(
        "blink_smile", [FRAME] * 40, BASELINE, "mid-cal-chal1",
    ) == main.CHALLENGE_PASSED

    rows = _rows(log_file)[1:]
    assert len(rows) == escalation.JOIN_MAX_FRAMES
    assert all(r[1:3] == ["mid-cal-chal1", "challenge"] for r in rows)
