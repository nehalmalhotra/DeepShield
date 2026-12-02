"""member_id is the member identity; phone_masked is only for display.

Two accounts whose phones end in the same 4 digits mask identically, so the
room protocol keys members by a stable per-account member_id instead, minted
at verify-otp and backfilled at join-verify for older records.
"""
from datetime import datetime, timezone

import pytest
import numpy as np
from fastapi.testclient import TestClient

import api.auth as auth
import api.main as main
from test_support import stub_face_pipeline
import rooms
import sessions
from auth_jwt import issue_token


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


@pytest.fixture(autouse=True)
def clear_state():
    auth.otp_store.clear()
    main.CALL_TOKENS.clear()
    rooms.ROOMS.clear()
    rooms._MEMBER_ROOMS.clear()
    yield
    auth.otp_store.clear()
    main.CALL_TOKENS.clear()
    rooms.ROOMS.clear()
    rooms._MEMBER_ROOMS.clear()


@pytest.fixture(autouse=True)
def mock_join_face_verification(monkeypatch):
    monkeypatch.setattr(
        main, "_decode_frame",
        lambda _data: np.zeros((8, 8, 3), dtype=np.uint8),
    )
    stub_face_pipeline(monkeypatch, main, lambda _frame: [0.1] * 128)


@pytest.fixture()
def client():
    return TestClient(main.app)


def _verified_user(client, phone, name):
    """Run the OTP flow, then mark the record enrolled. Returns the JWT."""
    sent = client.post("/auth/send-otp", json={"phone": phone, "name": name})
    otp = sent.json()["dev_otp"]
    token = client.post("/auth/verify-otp", json={"phone": phone, "otp": otp}).json()["token"]
    main.users_collection.update_one(
        {"phone": phone},
        {"$set": {"face_encoding": [0.1] * 128, **_identity_fields()}},
    )
    return token


def _call_token(client, jwt, phone):
    session_id, session = sessions.create_gaze_session(phone=phone, dot_count=sessions.GAZE_JOIN_DOT_COUNT)
    for i in range(sessions.GAZE_JOIN_DOT_COUNT):
        sessions.reveal_gaze(session_id, i)
        sessions.record_gaze_result(session, i, True, step_encoding=[0.1] * 128)
    response = client.post(
        "/call/join-verify",
        headers={"Authorization": f"Bearer {jwt}"},
        json={"frames": ["test-join-frame"], "gaze_session_id": session_id},
    )
    assert response.status_code == 200, response.json()
    return response.json()["call_token"]


def test_verify_otp_mints_a_twelve_hex_member_id(client):
    phone = "+919111100011"
    _verified_user(client, phone, "Ada")

    record = main.users_collection.find_one({"phone": phone})
    member_id = record["member_id"]

    assert len(member_id) == 12
    assert all(c in "0123456789abcdef" for c in member_id)


def test_member_id_is_stable_across_repeat_logins(client):
    phone = "+919111100012"
    _verified_user(client, phone, "Ada")
    first = main.users_collection.find_one({"phone": phone})["member_id"]

    auth.otp_store.clear()
    _verified_user(client, phone, "Ada")

    assert main.users_collection.find_one({"phone": phone})["member_id"] == first


def test_join_verify_backfills_a_missing_member_id(client):
    phone = "+919111100013"
    main.users_collection.insert_one({
        "phone": phone, "name": "Legacy", "face_encoding": [0.1] * 128,
        **_identity_fields(),
    })
    # No OTP round trip: this record predates member ids entirely.
    jwt = issue_token(phone, "Legacy")

    call_token = _call_token(client, jwt, phone)

    backfilled = main.users_collection.find_one({"phone": phone})["member_id"]
    assert len(backfilled) == 12
    assert main.CALL_TOKENS[call_token]["member_id"] == backfilled


def test_matching_phone_suffixes_get_distinct_ids_and_both_appear(client):
    alice_phone, bob_phone = "+919876543210", "+919000003210"
    alice_jwt = _verified_user(client, alice_phone, "Alice")
    bob_jwt = _verified_user(client, bob_phone, "Bob")

    alice_call = _call_token(client, alice_jwt, alice_phone)
    bob_call = _call_token(client, bob_jwt, bob_phone)

    alice_id = main.CALL_TOKENS[alice_call]["member_id"]
    bob_id = main.CALL_TOKENS[bob_call]["member_id"]
    assert alice_id != bob_id

    room_id = client.post(
        "/call/rooms", headers={"Authorization": f"Bearer {alice_call}"},
    ).json()["room_id"]
    joined = client.post(
        f"/call/rooms/{room_id}/join", headers={"Authorization": f"Bearer {bob_call}"},
    )

    members = joined.json()["members"]
    assert len(members) == 2
    # Identical masks, distinct ids — the collision the member_id exists for.
    assert {m["phone_masked"] for m in members} == {"******3210"}
    assert {m["member_id"] for m in members} == {alice_id, bob_id}
    assert {m["name"] for m in members} == {"Alice", "Bob"}


def test_room_snapshot_carries_self_member_id(client):
    alice_phone, bob_phone = "+919876543211", "+919000003211"
    alice_call = _call_token(client, _verified_user(client, alice_phone, "Alice"), alice_phone)
    bob_call = _call_token(client, _verified_user(client, bob_phone, "Bob"), bob_phone)

    room_id = client.post(
        "/call/rooms", headers={"Authorization": f"Bearer {alice_call}"},
    ).json()["room_id"]
    client.post(f"/call/rooms/{room_id}/join", headers={"Authorization": f"Bearer {bob_call}"})

    with client.websocket_connect(f"/call/monitor?token={bob_call}") as websocket:
        snapshot = websocket.receive_json()

    assert snapshot["type"] == "room_snapshot"
    assert snapshot["self_member_id"] == main.CALL_TOKENS[bob_call]["member_id"]
    assert snapshot["self_member_id"] != main.CALL_TOKENS[alice_call]["member_id"]
    assert {m["member_id"] for m in snapshot["members"]} == {
        main.CALL_TOKENS[alice_call]["member_id"],
        main.CALL_TOKENS[bob_call]["member_id"],
    }
