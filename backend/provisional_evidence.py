"""Persistence helpers for privacy-minimized enrollment attempt evidence."""

from datetime import datetime, timedelta, timezone
import hashlib
import math

from database.mongo import PyMongoError


ALLOWED_CHECKS = {
    "consent",
    "gaze",
    "frame_quality",
    "liveness",
    "face_match",
    "identity_consistency",
    "session_continuity",
}
ALLOWED_FAILURE_CODES = {
    "consent_required",
    "no_frames",
    "too_many_frames",
    "invalid_frame",
    "no_face_detected",
    "liveness_failed",
    "face_encoding_failed",
    "stored_face_invalid",
    "face_match_failed",
    "identity_inconsistent",
    "session_integrity_failed",
    "profile_commit_failed",
    "invalid_attempt_number",
    "verification_failed",
}
LIVENESS_RESULT_KEYS = {
    "gaze_passed",
    "prompt_passed",
    "face_match_passed",
    "identity_consistency_passed",
    "continuity_passed",
}


def failure_code(detail):
    normalized = (detail or "").lower()
    if "consent" in normalized:
        return "consent_required"
    if "too_many_frames" in normalized:
        return "too_many_frames"
    if "no frames" in normalized:
        return "no_frames"
    if "invalid_frame" in normalized:
        return "invalid_frame"
    if "landmarks" in normalized or "no face" in normalized:
        return "no_face_detected"
    if "liveness failed" in normalized:
        return "liveness_failed"
    if "face encoding failed" in normalized:
        return "face_encoding_failed"
    if "stored face encoding" in normalized:
        return "stored_face_invalid"
    if "face match failed" in normalized:
        return "face_match_failed"
    if "identity continuity" in normalized or "identity_inconsistent" in normalized:
        return "identity_inconsistent"
    if "session_integrity_failed" in normalized:
        return "session_integrity_failed"
    if "profile_not_committed" in normalized or "commit" in normalized:
        return "profile_commit_failed"
    if "invalid_attempt_number" in normalized:
        return "invalid_attempt_number"
    return "verification_failed"


def purge_expired_evidence(collection, now=None):
    now = now or datetime.now(timezone.utc)
    result = collection.delete_many({"expires_at": {"$lte": now}})
    return getattr(result, "deleted_count", 0)


def _utc_datetime(value):
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def record_provisional_evidence(
    collection,
    *,
    participant_id,
    session_id,
    prompt_index,
    prompt_code,
    attempt_number,
    server_timestamp=None,
    ttl_seconds,
    checks_attempted,
    checks_passed,
    valid_frame_count,
    invalid_frame_count,
    match_distance,
    liveness_results,
    failure_reasons,
):
    if not participant_id or not session_id:
        raise ValueError("trusted participant and session identifiers are required")
    if type(prompt_index) is not int or prompt_index < 0:
        raise ValueError("prompt_index must be a non-negative integer")
    if type(attempt_number) is not int or attempt_number < 1:
        raise ValueError("attempt_number must be a positive integer")
    if type(ttl_seconds) is not int or ttl_seconds < 1:
        raise ValueError("ttl_seconds must be a positive integer")

    now = server_timestamp or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    purge_expired_evidence(collection, now)

    event_key = ":".join(
        (str(participant_id), str(session_id), str(prompt_index), str(attempt_number))
    )
    event_id = hashlib.sha256(event_key.encode("utf-8")).hexdigest()

    safe_attempted = sorted(set(checks_attempted) & ALLOWED_CHECKS)
    safe_passed = sorted(set(checks_passed) & set(safe_attempted))
    safe_liveness = {
        key: liveness_results.get(key)
        if isinstance(liveness_results.get(key), bool) else None
        for key in LIVENESS_RESULT_KEYS
    }
    safe_failures = sorted(set(failure_reasons) & ALLOWED_FAILURE_CODES)
    safe_distance = None
    if isinstance(match_distance, (int, float)) and math.isfinite(match_distance):
        safe_distance = float(match_distance)

    record = {
        "_id": event_id,
        "participant_id": str(participant_id),
        "session_id": str(session_id),
        "prompt_index": prompt_index,
        "prompt_code": str(prompt_code)[:64],
        "attempt_number": attempt_number,
        "server_timestamp": now,
        "expires_at": now + timedelta(seconds=ttl_seconds),
        "verification_state": "provisional",
        "checks_attempted": safe_attempted,
        "checks_passed": safe_passed,
        "face_quality": {
            "valid_frame_count": max(0, int(valid_frame_count)),
            "invalid_frame_count": max(0, int(invalid_frame_count)),
            "assessment": "observed" if valid_frame_count > 0 else "insufficient",
        },
        "match_distance": safe_distance,
        "liveness_results": safe_liveness,
        "failure_reasons": safe_failures,
    }

    try:
        collection.insert_one(record)
    except PyMongoError:
        if collection.find_one({"_id": event_id}) is not None:
            return False
        raise
    return True


def mark_session_verified(
    collection, participant_id, session_id, successful_attempts, verified_at=None
):
    verified_at = verified_at or datetime.now(timezone.utc)
    matched_count = 0
    for attempt in successful_attempts:
        result = collection.update_one(
            {
                "participant_id": participant_id,
                "session_id": session_id,
                "prompt_index": attempt["prompt_index"],
                "attempt_number": attempt["attempt_number"],
            },
            {"$set": {
                "verification_state": "verified",
                "verified_at": verified_at,
            }},
        )
        matched_count += getattr(result, "matched_count", 0)
    return matched_count


def list_participant_evidence(collection, participant_id, limit=50, now=None):
    now = _utc_datetime(now or datetime.now(timezone.utc))
    purge_expired_evidence(collection, now)
    records = collection.find({"participant_id": participant_id})
    visible = [
        record for record in records
        if record.get("expires_at")
        and _utc_datetime(record["expires_at"]) > now
    ]
    visible.sort(
        key=lambda item: _utc_datetime(item["server_timestamp"]),
        reverse=True,
    )
    return visible[:limit]
