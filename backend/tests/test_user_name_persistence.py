"""The user's name survives the whole otp -> enrollment -> call path.

There is exactly ONE users_collection record per phone: /auth/verify-otp
creates it (phone + name), and successful consented enrollment adds the
trusted face/behavioral profiles. Provisional attempt evidence is separate.
`/call/join-verify` reads the name off the user record for the call session.
"""
from datetime import datetime, timezone

import pytest
import numpy as np
from fastapi.testclient import TestClient

import api.auth as auth
import api.main as main
from test_support import stub_face_pipeline
import sessions
from auth_jwt import decode_token


@pytest.fixture(autouse=True)
def clear_state():
    auth.otp_store.clear()
    main.CALL_TOKENS.clear()
    yield
    auth.otp_store.clear()
    main.CALL_TOKENS.clear()


@pytest.fixture()
def client():
    return TestClient(main.app)


def _records(phone):
    """Every in-memory record for `phone` (to assert there is only one)."""
    documents = getattr(main.users_collection, "_documents", None)
    if documents is None:
        pytest.skip("user store is not the in-memory collection")
    return [d for d in documents if d.get("phone") == phone]


def _verify_otp(client, phone, name):
    sent = client.post("/auth/send-otp", json={"phone": phone, "name": name})
    otp = sent.json()["dev_otp"]
    return client.post("/auth/verify-otp", json={"phone": phone, "otp": otp})


def _passed_gaze_session(phone, dot_count=sessions.GAZE_JOIN_DOT_COUNT):
    session_id, session = sessions.create_gaze_session(phone=phone, dot_count=dot_count)
    for i in range(dot_count):
        sessions.reveal_gaze(session_id, i)
        sessions.record_gaze_result(session, i, True, step_encoding=[0.1] * 128)
    return session_id


def _identity_fields():
    now = datetime.now(timezone.utc)
    return {
        "identity_verification": {
            "status": "verified",
            "checks_passed": 3,
            "checks_required": 3,
            "verified_at": now,
        },
        "enrollment_consent": {
            "version": main.ENROLLMENT_CONSENT_VERSION,
            "consented_at": now,
        },
    }


def test_verify_otp_creates_user_with_name_and_name_claim(client):
    phone = "+919000000001"

    response = _verify_otp(client, phone, "Ada Lovelace")

    assert response.status_code == 200
    assert decode_token(response.json()["token"])["name"] == "Ada Lovelace"

    records = _records(phone)
    assert len(records) == 1
    assert records[0]["name"] == "Ada Lovelace"
    assert not records[0].get("face_encoding")


def test_enrollment_updates_the_same_record_instead_of_adding_one(client):
    phone = "+919000000002"
    _verify_otp(client, phone, "Grace Hopper")

    main.users_collection.update_one(
        {"phone": phone},
        {"$set": {"face_encoding": [0.1] * 128, "baseline": {"reaction": 0.4},
                  "liveness_sessions": []}},
    )

    records = _records(phone)
    assert len(records) == 1
    assert records[0]["name"] == "Grace Hopper"
    assert records[0]["face_encoding"] == [0.1] * 128


def test_join_verify_404s_for_a_user_with_no_face_encoding(client):
    phone = "+919000000003"
    token = _verify_otp(client, phone, "Not Enrolled").json()["token"]

    response = client.post(
        "/call/join-verify",
        headers={"Authorization": f"Bearer {token}"},
        json={"frames": [], "gaze_session_id": _passed_gaze_session(phone)},
    )

    assert response.status_code == 404
    assert response.json() == {"detail": "not_enrolled"}


def test_call_session_name_is_the_enrolled_name(client, monkeypatch):
    phone = "+919000000004"
    token = _verify_otp(client, phone, "Alan Turing").json()["token"]
    main.users_collection.update_one(
        {"phone": phone},
        {"$set": {"face_encoding": [0.1] * 128, **_identity_fields()}},
    )
    monkeypatch.setattr(
        main, "_decode_frame",
        lambda _data: np.zeros((8, 8, 3), dtype=np.uint8),
    )
    stub_face_pipeline(monkeypatch, main, lambda _frame: [0.1] * 128)

    response = client.post(
        "/call/join-verify",
        headers={"Authorization": f"Bearer {token}"},
        json={"frames": ["fresh-join-frame"], "gaze_session_id": _passed_gaze_session(phone)},
    )

    assert response.status_code == 200
    call_token = response.json()["call_token"]
    assert main.CALL_TOKENS[call_token]["name"] == "Alan Turing"
    assert len(_records(phone)) == 1
