from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from threading import Barrier

import numpy as np
import pytest
from fastapi.testclient import TestClient

import api.main as main
import sessions
from api.face_utils import FaceEncodingError
from auth_jwt import issue_token


class _MemoryCollection:
    def __init__(self):
        self.documents = []

    def find_one(self, query):
        return next(
            (
                document for document in self.documents
                if all(document.get(key) == value for key, value in query.items())
            ),
            None,
        )

    def insert_one(self, document):
        self.documents.append(dict(document))

    def update_one(self, query, update):
        document = self.find_one(query)
        if document is None:
            return
        for key, value in update.get("$set", {}).items():
            document[key] = value


@pytest.fixture
def join_setup(monkeypatch):
    collection = _MemoryCollection()
    monkeypatch.setattr(main, "users_collection", collection)
    monkeypatch.setattr(
        main, "_decode_frame",
        lambda _data: np.zeros((8, 8, 3), dtype=np.uint8),
    )
    monkeypatch.setattr(main, "JOIN_FACE_MATCH_THRESHOLD", 0.6)
    main.CALL_TOKENS.clear()
    with TestClient(main.app) as client:
        yield client, collection
    main.CALL_TOKENS.clear()


def _passed_gaze_session(phone):
    session_id, session = sessions.create_gaze_session(phone=phone, dot_count=2)
    for index in range(2):
        sessions.reveal_gaze(session_id, index)
        sessions.record_gaze_result(session, index, True, step_encoding=[0.0] * 128)
    return session_id


def _request_join(client, phone, gaze_session_id, frames, **extra):
    return client.post(
        "/call/join-verify",
        headers={"Authorization": f"Bearer {issue_token(phone)}"},
        json={"gaze_session_id": gaze_session_id, "frames": frames, **extra},
    )


def _enrolled_user(phone, **fields):
    return {
        "phone": phone,
        "name": "Join User",
        "face_encoding": [0.0] * 128,
        "identity_verification": {
            "status": "verified",
            "checks_passed": 3,
            "checks_required": 3,
            "verified_at": datetime.now(timezone.utc),
        },
        "enrollment_consent": {
            "version": main.ENROLLMENT_CONSENT_VERSION,
            "consented_at": datetime.now(timezone.utc),
        },
        **fields,
    }


def test_join_matches_mean_of_multiple_server_generated_encodings(join_setup, monkeypatch):
    client, users = join_setup
    phone = "7000000001"
    users.insert_one(_enrolled_user(phone))
    gaze_id = _passed_gaze_session(phone)
    outputs = iter(([0.0] * 128, [0.01] * 128))
    monkeypatch.setattr(
        main.ml_signals, "compute_encoding", lambda _frame: next(outputs)
    )

    response = _request_join(client, phone, gaze_id, ["frame-1", "frame-2"])

    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["call_token"] in main.CALL_TOKENS
    assert main.CALL_TOKENS[body["call_token"]]["phone"] == phone


def test_join_rejects_mismatching_embedding_without_issuing_token(join_setup, monkeypatch):
    client, users = join_setup
    phone = "7000000002"
    users.insert_one(_enrolled_user(phone))
    gaze_id = _passed_gaze_session(phone)
    monkeypatch.setattr(main.ml_signals, "compute_encoding", lambda _frame: [1.0] * 128)

    response = _request_join(client, phone, gaze_id, ["frame"])

    assert response.json() == {"ok": False, "detail": "face_mismatch"}
    assert main.CALL_TOKENS == {}
    assert sessions.SESSIONS[gaze_id]["join_consumed"] is True


def test_join_rejects_missing_enrollment_without_issuing_token(join_setup):
    client, _users = join_setup
    phone = "7000000003"
    gaze_id = _passed_gaze_session(phone)

    response = _request_join(client, phone, gaze_id, ["frame"])

    assert response.status_code == 404
    assert response.json() == {"detail": "not_enrolled"}
    assert main.CALL_TOKENS == {}


@pytest.mark.parametrize(
    ("identity_status", "checks_passed"),
    [("incomplete", 0), ("verified", 4)],
)
def test_join_rejects_incomplete_identity_verification(
    join_setup, monkeypatch, identity_status, checks_passed
):
    client, users = join_setup
    phone = "7000000010"
    users.insert_one(_enrolled_user(
        phone,
        identity_verification={
            "status": identity_status,
            "checks_passed": checks_passed,
            "checks_required": 3,
            "verified_at": None,
        },
    ))
    gaze_id = _passed_gaze_session(phone)
    monkeypatch.setattr(
        main.ml_signals, "compute_encoding",
        lambda _frame: pytest.fail("face matching must not run for incomplete identity"),
    )

    response = _request_join(client, phone, gaze_id, ["frame"])

    assert response.json() == {
        "ok": False,
        "detail": "identity_verification_incomplete",
    }
    assert main.CALL_TOKENS == {}


def test_provisional_behavioral_baseline_does_not_block_eligible_join(
    join_setup, monkeypatch
):
    client, users = join_setup
    phone = "7000000011"
    users.insert_one(_enrolled_user(
        phone,
        behavioral_profile={
            "status": "provisional",
            "baseline": {
                "status": "provisional",
                "eligible_session_count": 1,
            },
        },
    ))
    gaze_id = _passed_gaze_session(phone)
    monkeypatch.setattr(
        main.ml_signals, "compute_encoding", lambda _frame: [0.0] * 128
    )

    response = _request_join(client, phone, gaze_id, ["frame"])

    assert response.json()["ok"] is True
    assert len(main.CALL_TOKENS) == 1


@pytest.mark.parametrize("checks_passed", [1, 2])
def test_development_partial_identity_can_join_after_gaze_and_face_match(
    join_setup, monkeypatch, checks_passed
):
    client, users = join_setup
    phone = "7000000014"
    monkeypatch.setattr(main, "APP_ENV", "development")
    monkeypatch.setenv("APP_ENV", "development")
    users.insert_one(_enrolled_user(
        phone,
        identity_verification={
            "status": "incomplete",
            "checks_passed": checks_passed,
            "checks_required": 3,
            "verified_at": None,
            "development_only": True,
        },
    ))
    gaze_id = _passed_gaze_session(phone)
    monkeypatch.setattr(
        main.ml_signals, "compute_encoding", lambda _frame: [0.0] * 128
    )

    response = _request_join(client, phone, gaze_id, ["frame"])

    assert response.json()["ok"] is True
    assert len(main.CALL_TOKENS) == 1
    summary = main._identity_verification_summary(users.find_one({"phone": phone}))
    assert summary["status"] == "incomplete"
    assert summary["call_eligible"] is True


def test_development_partial_join_does_not_require_new_marker(
    join_setup, monkeypatch
):
    client, users = join_setup
    phone = "7000000019"
    monkeypatch.setattr(main, "APP_ENV", "development")
    monkeypatch.setenv("APP_ENV", "development")
    users.insert_one(_enrolled_user(
        phone,
        identity_verification={
            "status": "incomplete",
            "checks_passed": 2,
            "checks_required": 3,
            "verified_at": None,
        },
    ))
    gaze_id = _passed_gaze_session(phone)
    monkeypatch.setattr(
        main.ml_signals, "compute_encoding", lambda _frame: [0.0] * 128
    )

    response = _request_join(client, phone, gaze_id, ["frame"])

    assert response.json()["ok"] is True
    assert len(main.CALL_TOKENS) == 1


@pytest.mark.parametrize("checks_passed", [0, 1, 2])
def test_production_does_not_allow_development_partial_identity_to_join(
    join_setup, monkeypatch, checks_passed
):
    client, users = join_setup
    phone = "7000000015"
    monkeypatch.setattr(main, "APP_ENV", "production")
    monkeypatch.setenv("APP_ENV", "production")
    users.insert_one(_enrolled_user(
        phone,
        identity_verification={
            "status": "incomplete",
            "checks_passed": checks_passed,
            "checks_required": 3,
            "verified_at": None,
        },
    ))
    gaze_id = _passed_gaze_session(phone)
    monkeypatch.setattr(
        main.ml_signals, "compute_encoding",
        lambda _frame: pytest.fail("face matching must not run in production"),
    )

    response = _request_join(client, phone, gaze_id, ["frame"])

    assert response.json() == {
        "ok": False,
        "detail": "identity_verification_incomplete",
    }
    assert main.CALL_TOKENS == {}


def test_development_partial_identity_with_zero_checks_cannot_join(
    join_setup, monkeypatch
):
    client, users = join_setup
    phone = "7000000017"
    monkeypatch.setattr(main, "APP_ENV", "development")
    monkeypatch.setenv("APP_ENV", "development")
    users.insert_one(_enrolled_user(
        phone,
        identity_verification={
            "status": "incomplete",
            "checks_passed": 0,
            "checks_required": 3,
            "verified_at": None,
            "development_only": True,
        },
    ))
    gaze_id = _passed_gaze_session(phone)
    monkeypatch.setattr(
        main.ml_signals, "compute_encoding",
        lambda _frame: pytest.fail("face matching must not run with zero checks"),
    )

    response = _request_join(client, phone, gaze_id, ["frame"])

    assert response.json() == {
        "ok": False,
        "detail": "identity_verification_incomplete",
    }
    assert main.CALL_TOKENS == {}


def test_production_still_allows_fully_verified_identity(join_setup, monkeypatch):
    client, users = join_setup
    phone = "7000000018"
    monkeypatch.setattr(main, "APP_ENV", "production")
    monkeypatch.setenv("APP_ENV", "production")
    users.insert_one(_enrolled_user(phone))
    gaze_id = _passed_gaze_session(phone)
    monkeypatch.setattr(
        main.ml_signals, "compute_encoding", lambda _frame: [0.0] * 128
    )

    response = _request_join(client, phone, gaze_id, ["frame"])

    assert response.json()["ok"] is True
    assert len(main.CALL_TOKENS) == 1


def test_profile_reports_identity_gaze_and_behavioral_baseline_separately(join_setup):
    client, users = join_setup
    phone = "7000000012"
    users.insert_one(_enrolled_user(
        phone,
        behavioral_profile={
            "status": "provisional",
            "baseline": {
                "status": "provisional",
                "eligible_session_count": 1,
            },
        },
    ))

    response = client.get(
        "/profile",
        headers={"Authorization": f"Bearer {issue_token(phone)}"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "identity_verification": {
            "status": "verified",
            "checks_passed": 3,
            "checks_required": 3,
            "call_eligible": True,
            "call_checks_required": 1,
            "development_partial_access": False,
        },
        "gaze_verification": {
            "status": "required_for_each_call",
            "required_dots": sessions.GAZE_JOIN_DOT_COUNT,
        },
        "behavioral_baseline": {
            "status": "provisional",
            "eligible_sessions": 1,
            "required_sessions": main.BEHAVIORAL_MIN_BASELINE_SESSIONS,
        },
    }


@pytest.mark.parametrize("checks_passed", [1, 2])
def test_profile_reports_development_partial_access_without_marking_verified(
    join_setup, monkeypatch, checks_passed
):
    client, users = join_setup
    phone = "7000000016"
    monkeypatch.setattr(main, "APP_ENV", "development")
    monkeypatch.setenv("APP_ENV", "development")
    users.insert_one(_enrolled_user(
        phone,
        identity_verification={
            "status": "incomplete",
            "checks_passed": checks_passed,
            "checks_required": 3,
            "verified_at": None,
        },
    ))

    response = client.get(
        "/profile",
        headers={"Authorization": f"Bearer {issue_token(phone)}"},
    )

    assert response.status_code == 200
    assert response.json()["identity_verification"] == {
        "status": "incomplete",
        "checks_passed": checks_passed,
        "checks_required": 3,
        "call_eligible": True,
        "call_checks_required": 1,
        "development_partial_access": True,
    }


def test_profile_requires_authentication(join_setup):
    client, _users = join_setup

    response = client.get("/profile")

    assert response.status_code == 401
    assert response.json() == {"detail": "missing_token"}


def test_legacy_profile_requires_three_distinct_successful_prompt_summaries():
    user = _enrolled_user(
        "7000000013",
        identity_verification=None,
        behavioral_profile={
            "enrollment_sessions": [{
                "prompt_summaries": [
                    {
                        "prompt_index": index,
                        "successful_attempt_number": 1,
                        "status": "passed",
                    }
                    for index in range(3)
                ],
            }],
        },
    )
    user.pop("identity_verification")

    assert main._identity_verification_summary(user)["status"] == "verified"

    user["behavioral_profile"]["enrollment_sessions"][0]["prompt_summaries"].pop()
    assert main._identity_verification_summary(user)["status"] == "incomplete"


def test_join_rejects_identity_without_valid_enrollment_consent(join_setup):
    client, users = join_setup
    phone = "7000000014"
    user = _enrolled_user(phone)
    user.pop("enrollment_consent")
    users.insert_one(user)
    gaze_id = _passed_gaze_session(phone)

    response = _request_join(client, phone, gaze_id, ["frame"])

    assert response.json() == {
        "ok": False,
        "detail": "identity_verification_incomplete",
    }
    assert main.CALL_TOKENS == {}


def test_join_rejects_empty_or_undecodable_frames(join_setup, monkeypatch):
    client, users = join_setup
    phone = "7000000004"
    users.insert_one(_enrolled_user(phone))
    gaze_id = _passed_gaze_session(phone)

    empty_response = _request_join(client, phone, gaze_id, [])
    assert empty_response.json() == {"ok": False, "detail": "no_frames"}
    assert sessions.SESSIONS[gaze_id]["join_consumed"] is True

    monkeypatch.setattr(main, "_decode_frame", lambda _data: None)
    invalid_gaze_id = _passed_gaze_session(phone)
    invalid_response = _request_join(
        client, phone, invalid_gaze_id, ["invalid-image"]
    )

    assert invalid_response.json() == {"ok": False, "detail": "invalid_frame"}
    assert main.CALL_TOKENS == {}


@pytest.mark.parametrize(
    ("encoding", "detail"),
    [
        (FaceEncodingError("no_face_detected"), "no_face_detected"),
        (FaceEncodingError("multiple_faces_detected"), "multiple_faces_detected"),
        ([float("nan")] * 128, "face_encoding_contains_non_finite_values"),
    ],
)
def test_join_rejects_unusable_face_encodings(join_setup, monkeypatch, encoding, detail):
    client, users = join_setup
    phone = "7000000005"
    users.insert_one(_enrolled_user(phone))
    gaze_id = _passed_gaze_session(phone)

    def compute(_frame):
        if isinstance(encoding, Exception):
            raise encoding
        return encoding

    monkeypatch.setattr(main.ml_signals, "compute_encoding", compute)
    response = _request_join(client, phone, gaze_id, ["frame"])

    assert response.json() == {"ok": False, "detail": detail}
    assert main.CALL_TOKENS == {}


def test_join_rejects_client_supplied_match_score(join_setup, monkeypatch):
    client, users = join_setup
    phone = "7000000006"
    users.insert_one(_enrolled_user(phone))
    gaze_id = _passed_gaze_session(phone)
    monkeypatch.setattr(main.ml_signals, "compute_encoding", lambda _frame: [0.0] * 128)

    response = _request_join(
        client, phone, gaze_id, ["frame"], face_match_score=1.0
    )

    assert response.status_code == 422
    assert main.CALL_TOKENS == {}


def test_gaze_session_cannot_mint_multiple_call_tokens(join_setup, monkeypatch):
    client, users = join_setup
    phone = "7000000007"
    users.insert_one(_enrolled_user(phone))
    gaze_id = _passed_gaze_session(phone)
    monkeypatch.setattr(main.ml_signals, "compute_encoding", lambda _frame: [0.0] * 128)

    first = _request_join(client, phone, gaze_id, ["frame"])
    second = _request_join(client, phone, gaze_id, ["frame"])

    assert first.json()["ok"] is True
    assert second.json() == {"ok": False, "detail": "gaze_check_failed"}
    assert len(main.CALL_TOKENS) == 1


def test_failed_face_check_consumes_gaze_session(join_setup, monkeypatch):
    client, users = join_setup
    phone = "7000000008"
    users.insert_one(_enrolled_user(phone))
    gaze_id = _passed_gaze_session(phone)
    monkeypatch.setattr(main.ml_signals, "compute_encoding", lambda _frame: [1.0] * 128)

    failed = _request_join(client, phone, gaze_id, ["frame"])
    retry = _request_join(client, phone, gaze_id, ["frame"])

    assert failed.json() == {"ok": False, "detail": "face_mismatch"}
    assert retry.json() == {"ok": False, "detail": "gaze_check_failed"}
    assert sessions.SESSIONS[gaze_id]["join_consumed"] is True
    assert main.CALL_TOKENS == {}


def test_concurrent_join_requests_can_claim_gaze_session_only_once(join_setup, monkeypatch):
    _client, users = join_setup
    phone = "7000000009"
    users.insert_one(_enrolled_user(phone))
    gaze_id = _passed_gaze_session(phone)
    monkeypatch.setattr(main.ml_signals, "compute_encoding", lambda _frame: [0.0] * 128)
    barrier = Barrier(3)

    def join():
        barrier.wait()
        return main._do_join_verify(phone, ["frame"], gaze_id)

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(join) for _ in range(2)]
        barrier.wait()
        results = [future.result() for future in futures]

    assert sum(result.get("ok") is True for result in results) == 1
    assert sum(result.get("detail") == "gaze_check_failed" for result in results) == 1
    assert len(main.CALL_TOKENS) == 1
