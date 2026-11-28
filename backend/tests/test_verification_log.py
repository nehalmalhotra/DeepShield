import asyncio
import csv
from datetime import datetime, timezone

import pytest

import livekit_monitoring as monitoring
import rooms
import verification_fusion as fusion
import verification_log

from tests.test_livekit_monitoring import _room_with_members

NOW = datetime(2026, 11, 29, 12, 0, 0, tzinfo=timezone.utc)


def _fused(**kwargs):
    defaults = {"signals": {"behavioral": 0.9, "genconvit": 0.4}}
    defaults.update(kwargs)
    return fusion.fuse_verification("verified", defaults.pop("signals"), 20.0, **defaults)


def _rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_rows_carry_score_and_per_signal_contributions(tmp_path):
    path = tmp_path / "logs" / "verification_results.csv"
    log = verification_log.VerificationCsvLog(path=path, enabled=True, trial_label="genuine")

    fused = _fused()
    log.record(room_id="ROOM01", member_id="member-sim", fused=fused,
               window_elapsed_seconds=20.0, identity_status="verified",
               baseline_status="established", now=NOW)
    log.record(room_id="ROOM01", member_id="member-sim", fused=fused,
               window_elapsed_seconds=21.0, identity_status="verified",
               baseline_status="established", now=NOW)

    rows = _rows(path)
    assert list(rows[0]) == list(verification_log.FIELDS)  # one header only
    assert len(rows) == 2
    row = rows[0]
    assert row["timestamp_utc"] == NOW.isoformat()
    assert row["trial_label"] == "genuine"
    assert row["member_id"] == "member-sim"
    assert row["status"] == fused["status"]
    assert float(row["fused_score"]) == pytest.approx(fused["score"])
    assert float(row["verified_min_score"]) == pytest.approx(fusion.FUSION_VERIFIED_MIN_SCORE)
    contributions = float(row["behavioral_contribution"]) + float(row["genconvit_contribution"])
    assert contributions == pytest.approx(fused["score"])
    assert float(row["behavioral_value"]) == pytest.approx(0.9)
    assert float(row["behavioral_weight"]) == pytest.approx(fusion.FUSION_WEIGHTS["behavioral"])


def test_missing_signals_and_ungated_scores_are_blank_not_zero(tmp_path):
    path = tmp_path / "v.csv"
    log = verification_log.VerificationCsvLog(path=path, enabled=True)
    gated = fusion.fuse_verification(
        "incomplete", {"behavioral": 0.8, "genconvit": None}, 20.0
    )

    log.record(room_id="R", member_id="member-dim", fused=gated,
               window_elapsed_seconds=20.0, identity_status="incomplete",
               baseline_status="missing", now=NOW)

    row = _rows(path)[0]
    assert row["status"] == "unverified"
    assert row["reason"] == "identity_not_verified"
    assert row["fused_score"] == ""
    assert row["behavioral_value"] != ""  # still recorded for analysis
    assert row["behavioral_contribution"] == ""
    assert row["genconvit_value"] == ""


def test_disabled_log_writes_nothing(tmp_path):
    path = tmp_path / "v.csv"
    verification_log.VerificationCsvLog(path=path, enabled=False).record(
        room_id="R", member_id="m", fused=_fused(), window_elapsed_seconds=1.0,
        identity_status="verified", baseline_status="established",
    )
    assert not path.exists()


def test_unwritable_csv_never_breaks_monitoring(tmp_path, caplog):
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x")
    log = verification_log.VerificationCsvLog(path=blocker / "v.csv", enabled=True)
    for _ in range(3):
        log.record(room_id="R", member_id="m", fused=_fused(), window_elapsed_seconds=1.0,
                   identity_status="verified", baseline_status="established")
    assert sum("Could not write verification CSV" in r.getMessage() for r in caplog.records) == 1


def test_every_pipeline_verification_is_logged(tmp_path, monkeypatch):
    path = tmp_path / "v.csv"
    monkeypatch.setattr(
        verification_log, "verification_csv",
        verification_log.VerificationCsvLog(path=path, enabled=True),
    )

    async def run():
        room_id = _room_with_members(("member-a", "Alice"))
        service = monitoring.LiveKitMonitoringService()
        try:
            pipeline = monitoring.ParticipantPipeline(
                monitoring.RoomMonitor(service, room_id),
                "member-a",
                rooms.get_room(room_id)["members"]["member-a"],
                "established",
                {"status": "available", "snapshot": None, "reason_codes": []},
            )
            now = monitoring.time.monotonic()
            pipeline.track_started_monotonic = now - 20.0
            pipeline.last_assessed_risk = {"status": "low_risk", "risk": 0.2}
            pipeline.last_assessed_monotonic = now
            pipeline.summary()
            pipeline.summary()
        finally:
            await service.close()

    asyncio.run(run())
    rows = _rows(path)
    assert len(rows) == 2
    assert rows[0]["member_id"] == "member-a"
    assert rows[0]["status"] == "verified"
    assert float(rows[0]["fused_score"]) == pytest.approx(0.8)
    assert float(rows[0]["behavioral_contribution"]) == pytest.approx(0.8)
    assert rows[0]["baseline_status"] == "established"
