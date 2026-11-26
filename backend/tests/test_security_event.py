from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from api.security_event import (
    ParticipantAnalysisSubmission,
    build_participant_analysis_event,
)


def _submission(**overrides):
    values = {
        "schema_version": "1.0",
        "meeting_id": "meeting-123",
        "assessment_sequence": 7,
        "claimed_observation_time": datetime(2026, 11, 25, tzinfo=timezone.utc),
        "model_version": "face-worker-1",
        "processing_status": "ready",
        "evidence_sufficiency": "sufficient",
        "risk_summary": {"status": "low_risk", "score": 0.18},
        "reason_codes": ["quality_ok"],
    }
    values.update(overrides)
    return values


def test_builder_derives_identity_provenance_and_receipt_time():
    submission = ParticipantAnalysisSubmission.model_validate(_submission())
    received_at = datetime(2026, 11, 25, 1, tzinfo=timezone.utc)

    event = build_participant_analysis_event(
        submission,
        authorized_meeting_id="meeting-123",
        authenticated_participant_id="server-member-42",
        server_received_at=received_at,
    )

    assert event.participant_id == "server-member-42"
    assert event.source == "participant_reported"
    assert event.server_received_at == received_at
    assert event.meeting_id == "meeting-123"


@pytest.mark.parametrize(
    "untrusted_field",
    ["participant_id", "source", "server_received_at", "face_encoding",
     "behavioral_baseline", "landmarks", "frame"],
)
def test_submission_rejects_identity_provenance_and_biometric_fields(untrusted_field):
    with pytest.raises(ValidationError):
        ParticipantAnalysisSubmission.model_validate(
            _submission(**{untrusted_field: "must-not-be-accepted"})
        )


def test_builder_rejects_meeting_mismatch():
    submission = ParticipantAnalysisSubmission.model_validate(_submission())

    with pytest.raises(ValueError, match="meeting_id_mismatch"):
        build_participant_analysis_event(
            submission,
            authorized_meeting_id="another-meeting",
            authenticated_participant_id="server-member-42",
        )


def test_submission_rejects_raw_fields_and_naive_observation_time():
    with pytest.raises(ValidationError):
        ParticipantAnalysisSubmission.model_validate(
            _submission(landmarks=[{"x": 0.1, "y": 0.2}])
        )
    with pytest.raises(ValidationError, match="timezone"):
        ParticipantAnalysisSubmission.model_validate(
            _submission(claimed_observation_time=datetime(2026, 11, 25))
        )
