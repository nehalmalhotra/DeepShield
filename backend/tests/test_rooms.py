import pytest

import rooms


@pytest.fixture(autouse=True)
def clear_rooms():
    rooms.ROOMS.clear()
    rooms._MEMBER_ROOMS.clear()
    yield
    rooms.ROOMS.clear()
    rooms._MEMBER_ROOMS.clear()


def test_create_room_yields_unique_six_character_ids():
    room_ids = {rooms.create_room() for _ in range(20)}

    assert len(room_ids) == 20
    assert all(len(room_id) == 6 for room_id in room_ids)
    assert all(character in rooms.ROOM_ID_ALPHABET for room_id in room_ids for character in room_id)


def test_join_adds_member():
    room_id = rooms.create_room()

    rooms.join_room(room_id, "m-alice", "9876543210", "Alice")

    assert rooms.ROOMS[room_id]["members"]["m-alice"]["name"] == "Alice"
    assert rooms.ROOMS[room_id]["members"]["m-alice"]["state"] == "offline"


def test_joining_second_room_moves_member():
    first = rooms.create_room()
    second = rooms.create_room()

    rooms.join_room(first, "m-alice", "9876543210", "Alice")
    rooms.join_room(second, "m-alice", "9876543210", "Alice")

    assert "m-alice" not in rooms.ROOMS[first]["members"]
    assert "m-alice" in rooms.ROOMS[second]["members"]


def test_rejoining_the_same_room_replaces_the_entry_in_place():
    room_id = rooms.create_room()
    rooms.join_room(room_id, "m-alice", "9876543210", "Alice")
    rooms.ROOMS[room_id]["members"]["m-alice"]["state"] = "unknown"

    rooms.join_room(room_id, "m-alice", "9876543210", "Alice")

    assert len(rooms.ROOMS[room_id]["members"]) == 1
    assert rooms.ROOMS[room_id]["members"]["m-alice"]["state"] == "offline"


def test_two_members_sharing_a_phone_suffix_stay_separate():
    """phone_masked collides on the last 4 digits; member_id must not."""
    room_id = rooms.create_room()

    rooms.join_room(room_id, "m-alice", "9876543210", "Alice")
    rooms.join_room(room_id, "m-bob", "9000003210", "Bob")

    members = rooms.snapshot(room_id)

    assert len(members) == 2
    assert {m["phone_masked"] for m in members} == {"******3210"}
    assert {m["member_id"] for m in members} == {"m-alice", "m-bob"}
    assert {m["name"] for m in members} == {"Alice", "Bob"}


def test_snapshot_masks_phone():
    room_id = rooms.create_room()
    rooms.join_room(room_id, "m-alice", "+919876543210", "Alice")

    members = rooms.snapshot(room_id)

    assert members == [{
        "member_id": "m-alice",
        "name": "Alice",
        "phone_masked": "******3210",
        "identity_verification_status": "unavailable",
        "gaze_verification_status": "unavailable",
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
