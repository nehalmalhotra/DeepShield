from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

import api.main as main
import database.mongo as mongo
import sessions
from auth_jwt import issue_token
from provisional_evidence import (
    list_participant_evidence,
    purge_expired_evidence,
    record_provisional_evidence,
)


def _record(collection, participant_id, session_id, now):
    return record_provisional_evidence(
        collection,
        participant_id=participant_id,
        session_id=session_id,
        prompt_index=0,
        prompt_code="blink_nod",
        attempt_number=1,
        server_timestamp=now,
        ttl_seconds=60,
        checks_attempted=["consent", "frame_quality", "liveness"],
        checks_passed=["consent"],
        valid_frame_count=2,
        invalid_frame_count=1,
        match_distance=0.42,
        liveness_results={
            "prompt_passed": False,
            "face_match_passed": None,
        },
        failure_reasons=["liveness_failed", "untrusted-client-reason"],
    )


def test_evidence_is_minimized_and_duplicate_attempts_are_idempotent():
    collection = mongo._InMemoryCollection()
    now = datetime.now(timezone.utc)

    assert _record(collection, "member-a", "session-a", now) is True
    assert _record(collection, "member-a", "session-a", now) is False

    records = collection.find({})
    assert len(records) == 1
    record = records[0]
    assert record["participant_id"] == "member-a"
    assert record["server_timestamp"] == now
    assert record["expires_at"] == now + timedelta(seconds=60)
    assert record["failure_reasons"] == ["liveness_failed"]
    assert record["liveness_results"]["prompt_passed"] is False
    assert not {
        "frames",
        "face_encoding",
        "landmarks",
        "features",
        "behavioral_baseline",
    }.intersection(record)


def test_expired_evidence_is_removed_and_not_returned():
    collection = mongo._InMemoryCollection()
    now = datetime.now(timezone.utc)
    _record(collection, "member-a", "session-a", now)

    assert purge_expired_evidence(collection, now + timedelta(seconds=61)) == 1
    assert list_participant_evidence(
        collection, "member-a", now=now + timedelta(seconds=61)
    ) == []


def test_evidence_endpoint_is_authenticated_and_scoped_to_server_identity(monkeypatch):
    users = mongo._InMemoryCollection()
    evidence = mongo._InMemoryCollection()
    users.insert_one({"phone": "+919000000001", "member_id": "member-a"})
    users.insert_one({"phone": "+919000000002", "member_id": "member-b"})
    now = datetime.now(timezone.utc)
    _record(evidence, "member-a", "session-a", now)
    _record(evidence, "member-b", "session-b", now)
    monkeypatch.setattr(main, "users_collection", users)
    monkeypatch.setattr(main, "provisional_evidence_collection", evidence)

    client = TestClient(main.app)
    response = client.get(
        "/enroll/provisional-evidence?participant_id=member-b",
        headers={"Authorization": f"Bearer {issue_token('+919000000001')}"},
    )
    unauthorized = client.get("/enroll/provisional-evidence")

    assert response.status_code == 200
    assert [item["participant_id"] for item in response.json()["records"]] == [
        "member-a"
    ]
    assert unauthorized.status_code == 401


def test_consent_is_server_timestamped_and_owner_scoped():
    session_id, session = sessions.create_session(
        phone="+919000000001", prompt_count=1
    )
    client = TestClient(main.app)
    denied = client.post(
        "/enroll/consent",
        headers={"Authorization": f"Bearer {issue_token('+919000000002')}"},
        json={"session_id": session_id, "consent": True},
    )
    accepted_with_client_timestamp = client.post(
        "/enroll/consent",
        headers={"Authorization": f"Bearer {issue_token('+919000000001')}"},
        json={
            "session_id": session_id,
            "consent": True,
            "consented_at": "2000-01-01T00:00:00Z",
        },
    )
    accepted = client.post(
        "/enroll/consent",
        headers={"Authorization": f"Bearer {issue_token('+919000000001')}"},
        json={"session_id": session_id, "consent": True},
    )

    assert denied.status_code == 403
    assert accepted_with_client_timestamp.status_code == 422
    assert accepted.status_code == 200
    assert session["enrollment_consent"]["consented_at"].tzinfo is not None

    sessions.SESSIONS.pop(session_id, None)


def test_linked_enrollment_gaze_session_requires_recorded_consent():
    session_id, session = sessions.create_session(
        phone="+919000000001", prompt_count=1
    )
    client = TestClient(main.app)
    headers = {"Authorization": f"Bearer {issue_token('+919000000001')}"}

    rejected = client.get(
        "/enroll/gaze-challenge",
        params={"dot_count": 3, "enrollment_session_id": session_id},
        headers=headers,
    )
    assert rejected.status_code == 403

    session["enrollment_consent"] = {
        "version": main.ENROLLMENT_CONSENT_VERSION,
        "consented_at": datetime.now(timezone.utc),
    }
    accepted = client.get(
        "/enroll/gaze-challenge",
        params={"dot_count": 3, "enrollment_session_id": session_id},
        headers=headers,
    )
    assert accepted.status_code == 200
    assert session["gaze_session_id"] == accepted.json()["session_id"]
    gaze_id = session["gaze_session_id"]
    gaze_session = sessions.SESSIONS[gaze_id]
    assert gaze_session["enrollment_session_id"] == session_id

    sessions.SESSIONS.pop(session_id, None)
    sessions.SESSIONS.pop(gaze_id, None)
