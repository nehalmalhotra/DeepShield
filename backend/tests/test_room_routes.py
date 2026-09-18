import time

import pytest
from fastapi.testclient import TestClient

import api.main as main
import rooms


@pytest.fixture(autouse=True)
def clear_state():
    rooms.ROOMS.clear()
    rooms._MEMBER_ROOMS.clear()
    main.CALL_TOKENS.clear()
    yield
    rooms.ROOMS.clear()
    rooms._MEMBER_ROOMS.clear()
    main.CALL_TOKENS.clear()


def add_call_token(token, phone, name, member_id=None):
    main.CALL_TOKENS[token] = {
        "phone": phone,
        "member_id": member_id or f"mid-{token}",
        "name": name,
        "room_id": None,
        "created": time.time(),
    }


def auth(token):
    return {"Authorization": f"Bearer {token}"}


def test_create_join_and_get_room_shows_both_members():
    add_call_token("token-a", "9876543210", "Alice")
    add_call_token("token-b", "9123456780", "Bob")
    client = TestClient(main.app)

    created = client.post("/call/rooms", headers=auth("token-a"))
    room_id = created.json()["room_id"]

    joined = client.post(f"/call/rooms/{room_id}/join", headers=auth("token-b"))
    fetched = client.get(f"/call/rooms/{room_id}", headers=auth("token-a"))

    assert created.status_code == 200
    assert joined.status_code == 200
    assert fetched.status_code == 200
    assert {member["name"] for member in fetched.json()["members"]} == {"Alice", "Bob"}
    assert main.CALL_TOKENS["token-a"]["room_id"] == room_id
    assert main.CALL_TOKENS["token-b"]["room_id"] == room_id


def test_non_member_get_is_forbidden():
    add_call_token("owner", "9876543210", "Alice")
    add_call_token("outsider", "9123456780", "Bob")
    client = TestClient(main.app)
    room_id = client.post("/call/rooms", headers=auth("owner")).json()["room_id"]

    response = client.get(f"/call/rooms/{room_id}", headers=auth("outsider"))

    assert response.status_code == 403
    assert response.json() == {"detail": "not_room_member"}


def test_unknown_room_is_not_found():
    add_call_token("token", "9876543210", "Alice")
    client = TestClient(main.app)

    response = client.post("/call/rooms/ABCDEF/join", headers=auth("token"))

    assert response.status_code == 404
    assert response.json() == {"detail": "room_not_found"}


def test_missing_or_invalid_call_token_is_unauthorized():
    client = TestClient(main.app)

    missing = client.post("/call/rooms")
    invalid = client.post("/call/rooms", headers=auth("invalid"))

    assert missing.status_code == 401
    assert invalid.status_code == 401
