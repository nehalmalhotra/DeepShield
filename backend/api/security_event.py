"""Versioned, privacy-minimized participant analysis event contract."""

from datetime import datetime, timezone
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator


ReasonCode = Annotated[
    str,
    StringConstraints(pattern=r"^[a-z0-9][a-z0-9_.-]{0,63}$"),
]


class SanitizedRiskSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["low_risk", "elevated_risk", "unverified", "insufficient"]
    score: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class ParticipantAnalysisSubmission(BaseModel):
    """Client-supplied fields; identity, provenance, and receipt time are excluded."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        protected_namespaces=(),
    )

    schema_version: Literal["1.0"]
    meeting_id: str = Field(min_length=1, max_length=128)
    assessment_sequence: int = Field(ge=1)
    claimed_observation_time: datetime
    model_version: str = Field(min_length=1, max_length=128)
    processing_status: Literal["ready", "warming_up", "unavailable", "error"]
    evidence_sufficiency: Literal["sufficient", "insufficient"]
    risk_summary: SanitizedRiskSummary
    reason_codes: list[ReasonCode] = Field(default_factory=list, max_length=16)

    @field_validator("claimed_observation_time")
    @classmethod
    def require_timezone_on_claimed_time(cls, value):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("claimed_observation_time_must_include_timezone")
        return value


class ParticipantAnalysisEvent(BaseModel):
    """Server-enriched event safe for room-scoped dashboard distribution."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    schema_version: Literal["1.0"]
    meeting_id: str = Field(min_length=1, max_length=128)
    participant_id: str = Field(min_length=1, max_length=128)
    assessment_sequence: int = Field(ge=1)
    server_received_at: datetime
    claimed_observation_time: datetime
    source: Literal["participant_reported"]
    model_version: str = Field(min_length=1, max_length=128)
    processing_status: Literal["ready", "warming_up", "unavailable", "error"]
    evidence_sufficiency: Literal["sufficient", "insufficient"]
    risk_summary: SanitizedRiskSummary
    reason_codes: list[ReasonCode] = Field(default_factory=list, max_length=16)


def build_participant_analysis_event(
    submission,
    *,
    authorized_meeting_id,
    authenticated_participant_id,
    server_received_at=None,
):
    """Bind client analysis to the authenticated room identity and provenance."""
    if not isinstance(submission, ParticipantAnalysisSubmission):
        raise TypeError("submission_must_be_participant_analysis_submission")
    if submission.meeting_id != authorized_meeting_id:
        raise ValueError("meeting_id_mismatch")
    if not authenticated_participant_id:
        raise ValueError("authenticated_participant_id_required")

    return ParticipantAnalysisEvent(
        schema_version=submission.schema_version,
        meeting_id=authorized_meeting_id,
        participant_id=authenticated_participant_id,
        assessment_sequence=submission.assessment_sequence,
        server_received_at=server_received_at or datetime.now(timezone.utc),
        claimed_observation_time=submission.claimed_observation_time,
        source="participant_reported",
        model_version=submission.model_version,
        processing_status=submission.processing_status,
        evidence_sufficiency=submission.evidence_sufficiency,
        risk_summary=submission.risk_summary,
        reason_codes=submission.reason_codes,
    )
