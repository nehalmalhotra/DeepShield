import pytest

import rooms


@pytest.fixture(autouse=True)
def clear_rooms():
    rooms.ROOMS.clear()
    rooms._PHONE_ROOMS.clear()
    yield
    rooms.ROOMS.clear()
    rooms._PHONE_ROOMS.clear()


def test_create_room_yields_unique_six_character_ids():
    room_ids = {rooms.create_room() for _ in range(20)}

    assert len(room_ids) == 20
    assert all(len(room_id) == 6 for room_id in room_ids)
    assert all(character in rooms.ROOM_ID_ALPHABET for room_id in room_ids for character in room_id)


def test_join_adds_member():
    room_id = rooms.create_room()

    rooms.join_room(room_id, "9876543210", "Alice")

    assert rooms.ROOMS[room_id]["members"]["9876543210"]["name"] == "Alice"
    assert rooms.ROOMS[room_id]["members"]["9876543210"]["state"] == "offline"


def test_joining_second_room_moves_member():
    first = rooms.create_room()
    second = rooms.create_room()

    rooms.join_room(first, "9876543210", "Alice")
    rooms.join_room(second, "9876543210", "Alice")

    assert "9876543210" not in rooms.ROOMS[first]["members"]
    assert "9876543210" in rooms.ROOMS[second]["members"]


def test_snapshot_masks_phone():
    room_id = rooms.create_room()
    rooms.join_room(room_id, "+919876543210", "Alice")

    members = rooms.snapshot(room_id)

    assert members == [{
        "name": "Alice",
        "phone_masked": "******3210",
        "state": "offline",
        "last_seen": members[0]["last_seen"],
    }]
    assert "+919876543210" not in str(members)
    assert "ws" not in members[0]


def test_evict_removes_rooms_past_ttl(monkeypatch):
    now = 1000.0
    monkeypatch.setattr(rooms.time, "time", lambda: now)
    room_id = rooms.create_room()

    monkeypatch.setattr(
        rooms.time,
        "time",
        lambda: now + rooms.ROOM_TTL_SECONDS + 1,
    )
    rooms.evict_expired()

    assert room_id not in rooms.ROOMS
