"""The display name is write-once.

It is taken from the OTP that first creates the user record. A later login
submitting a different name must not rename an enrolled identity, because
that name is what everyone else in a call sees next to the traffic light.
"""
import pytest
from fastapi.testclient import TestClient

import api.auth as auth
import api.main as main
import rooms
import sessions
from _helpers import FRAME, patch_encoder
from auth_jwt import decode_token


# Join-verify straight to a call token: the join occlusion step is
# covered in test_join_occlusion.py.
pytestmark = pytest.mark.usefixtures("join_without_occlusion")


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
def matching_face(monkeypatch):
    """join-verify now face-matches its frames: the mocked encoder reports
    one face whose encoding equals the seeded [0.1] * 128 baseline."""
    patch_encoder(monkeypatch)


@pytest.fixture()
def client():
    return TestClient(main.app)


def _otp_login(client, phone, name):
    """One full send-otp -> verify-otp round trip. Returns the JWT."""
    auth.otp_store.clear()  # skip the resend cooldown
    otp = client.post("/auth/send-otp", json={"phone": phone, "name": name}).json()["dev_otp"]
    response = client.post("/auth/verify-otp", json={"phone": phone, "otp": otp})
    assert response.status_code == 200, response.json()
    return response.json()["token"]


def _call_token(client, jwt, phone):
    session_id, session = sessions.create_gaze_session(phone=phone, dot_count=2)
    for i in range(2):
        sessions.record_gaze_result(session, i, True)
    response = client.post(
        "/call/join-verify",
        headers={"Authorization": f"Bearer {jwt}"},
        json={"frames": [FRAME] * 3, "gaze_session_id": session_id},
    )
    assert response.status_code == 200, response.json()
    return response.json()["call_token"]


def test_second_login_with_a_different_name_keeps_the_original(client):
    phone = "9222200021"

    first_jwt = _otp_login(client, phone, "Ada Lovelace")
    assert decode_token(first_jwt)["name"] == "Ada Lovelace"

    second_jwt = _otp_login(client, phone, "Someone Else")

    # The JWT carries the STORED name, not the submitted one.
    assert decode_token(second_jwt)["name"] == "Ada Lovelace"
    assert main.users_collection.find_one({"phone": phone})["name"] == "Ada Lovelace"


def test_call_me_still_shows_the_original_name(client):
    phone = "9222200022"

    _otp_login(client, phone, "Grace Hopper")
    main.users_collection.update_one(
        {"phone": phone}, {"$set": {"face_encoding": [0.1] * 128}},
    )

    impostor_jwt = _otp_login(client, phone, "Not Grace")
    call_token = _call_token(client, impostor_jwt, phone)

    body = client.get("/call/me", headers={"Authorization": f"Bearer {call_token}"}).json()

    assert body["name"] == "Grace Hopper"
    assert main.CALL_TOKENS[call_token]["name"] == "Grace Hopper"


def test_the_room_shows_the_original_name(client):
    phone = "9222200023"

    _otp_login(client, phone, "Alan Turing")
    main.users_collection.update_one(
        {"phone": phone}, {"$set": {"face_encoding": [0.1] * 128}},
    )
    renamed_jwt = _otp_login(client, phone, "Definitely Alan")
    call_token = _call_token(client, renamed_jwt, phone)

    headers = {"Authorization": f"Bearer {call_token}"}
    room_id = client.post("/call/rooms", headers=headers).json()["room_id"]
    members = client.get(f"/call/rooms/{room_id}", headers=headers).json()["members"]

    assert [m["name"] for m in members] == ["Alan Turing"]


def test_a_record_with_no_name_yet_still_accepts_one(client):
    """Write-once, not write-never: a nameless legacy record gets filled in."""
    phone = "9222200024"
    main.users_collection.insert_one({"phone": phone, "name": None})

    jwt = _otp_login(client, phone, "Backfilled")

    assert decode_token(jwt)["name"] == "Backfilled"
    assert main.users_collection.find_one({"phone": phone})["name"] == "Backfilled"
