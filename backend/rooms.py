import os
import secrets
import time


ROOM_TTL_SECONDS = float(os.getenv("ROOM_TTL_SECONDS", "7200"))
MEMBER_STALE_SECONDS = float(os.getenv("MEMBER_STALE_SECONDS", "30"))
ROOM_ID_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
ROOM_ID_LENGTH = 6

ROOMS = {}
_PHONE_ROOMS = {}


class RoomNotFoundError(Exception):
    pass


def evict_expired():
    now = time.time()
    expired_ids = [
        room_id for room_id, room in ROOMS.items()
        if now - room["last_activity"] > ROOM_TTL_SECONDS
    ]
    for room_id in expired_ids:
        room = ROOMS.pop(room_id)
        for phone in room["members"]:
            if _PHONE_ROOMS.get(phone) == room_id:
                del _PHONE_ROOMS[phone]


def create_room():
    evict_expired()
    while True:
        room_id = "".join(secrets.choice(ROOM_ID_ALPHABET) for _ in range(ROOM_ID_LENGTH))
        if room_id not in ROOMS:
            now = time.time()
            ROOMS[room_id] = {
                "created": now,
                "last_activity": now,
                "members": {},
            }
            return room_id


def get_room(room_id):
    evict_expired()
    return ROOMS.get(room_id)


def _require_room(room_id):
    room = get_room(room_id)
    if room is None:
        raise RoomNotFoundError(room_id)
    return room


def join_room(room_id, phone, name):
    room = _require_room(room_id)
    previous_room_id = _PHONE_ROOMS.get(phone)
    if previous_room_id and previous_room_id != room_id:
        previous_room = ROOMS.get(previous_room_id)
        if previous_room is not None:
            previous_room["members"].pop(phone, None)
            previous_room["last_activity"] = time.time()

    now = time.time()
    member = room["members"].get(phone)

    if member is None:
        room["members"][phone] = {
            "name": name,
            "state": "offline",
            "last_seen": now,
            "ws": None,
        }
    else:
        # Same phone re-joining the room it is already in (a fresh call token
        # after a RED revocation, say): update the one entry in place rather
        # than adding a second, and drop it back to offline until its new
        # monitor socket connects.
        member["name"] = name
        member["state"] = "offline"
        member["last_seen"] = now
        member["ws"] = None

    room["last_activity"] = now
    _PHONE_ROOMS[phone] = room_id
    return room


def leave_room(room_id, phone):
    room = _require_room(room_id)
    room["members"].pop(phone, None)
    if _PHONE_ROOMS.get(phone) == room_id:
        del _PHONE_ROOMS[phone]
    room["last_activity"] = time.time()


def snapshot(room_id):
    room = _require_room(room_id)
    now = time.time()
    result = []
    for phone, member in room["members"].items():
        state = member["state"]
        if now - member["last_seen"] > MEMBER_STALE_SECONDS:
            state = "stale"
        result.append({
            "name": member["name"],
            "phone_masked": f"******{phone[-4:]}",
            "state": state,
            "last_seen": member["last_seen"],
        })
    room["last_activity"] = now
    return result


async def broadcast(room_id, message, exclude_phone=None):
    room = _require_room(room_id)
    room["last_activity"] = time.time()
    for phone, member in list(room["members"].items()):
        if phone == exclude_phone or member["ws"] is None:
            continue
        try:
            await member["ws"].send_json(message)
        except Exception:
            member["ws"] = None
            member["state"] = "offline"
            member["last_seen"] = time.time()
