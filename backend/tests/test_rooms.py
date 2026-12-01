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
        "check_in_progress": False,
        "check_id": None,
        "check_deadline_at": None,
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


# ── Check in progress (step 3) ──────────────────────────────────────────────

def test_a_member_starts_with_no_check_and_a_rejoin_keeps_its_check(monkeypatch):
    monkeypatch.setattr(rooms.time, "time", lambda: 1000.0)
    room_id = rooms.create_room()
    rooms.join_room(room_id, "m-a", "9000000001", "A")
    member = rooms.get_room(room_id)["members"]["m-a"]
    assert member["check_in_progress"] is False

    rooms.start_check(member, "chk-1", "occlusion", 1000.0, 1020.0)
    rooms.join_room(room_id, "m-a", "9000000001", "A")
    assert rooms.get_room(room_id)["members"]["m-a"]["check_id"] == "chk-1"


def test_check_active_is_capped_at_the_deadline():
    member = {}
    rooms.start_check(member, "chk-1", "liveness", 100.0, 120.0)
    assert rooms.check_active(member, now=119.9) is True
    assert rooms.check_active(member, now=120.0) is False
    assert member["check_in_progress"] is True  # expired, but never ended


def test_end_check_returns_the_check_and_is_idempotent():
    member = {}
    rooms.start_check(member, "chk-1", "liveness", 100.0, 120.0)
    ended = rooms.end_check(member)
    assert ended["check_id"] == "chk-1" and ended["check_kind"] == "liveness"
    assert member["check_in_progress"] is False and member["check_id"] is None
    assert rooms.end_check(member) is None
    assert rooms.check_active(None) is False


def test_snapshot_shows_only_a_running_check(monkeypatch):
    clock = {"now": 1000.0}
    monkeypatch.setattr(rooms.time, "time", lambda: clock["now"])
    room_id = rooms.create_room()
    rooms.join_room(room_id, "m-a", "9000000001", "A")
    rooms.start_check(rooms.get_room(room_id)["members"]["m-a"], "chk-1", "occlusion", 1000.0, 1020.0)

    (running,) = rooms.snapshot(room_id)
    assert (running["check_in_progress"], running["check_id"], running["check_deadline_at"]) == (
        True, "chk-1", 1020.0,
    )
    clock["now"] = 1021.0
    (expired,) = rooms.snapshot(room_id)
    assert (expired["check_in_progress"], expired["check_id"], expired["check_deadline_at"]) == (
        False, None, None,
    )
