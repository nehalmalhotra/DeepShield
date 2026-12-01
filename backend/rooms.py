import os
import secrets
import time


ROOM_TTL_SECONDS = float(os.getenv("ROOM_TTL_SECONDS", "7200"))
MEMBER_STALE_SECONDS = float(os.getenv("MEMBER_STALE_SECONDS", "30"))
ROOM_ID_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
ROOM_ID_LENGTH = 6

ROOMS = {}
# member_id -> room_id. Members are keyed by member_id, never by phone: two
# accounts can share a phone's last 4 digits (all phone_masked shows), so the
# mask is a display field and the member_id is the identity.
_MEMBER_ROOMS = {}


class RoomNotFoundError(Exception):
    pass


# Per-participant liveness check state (see start_check). A check is a
# challenge or occlusion prompt in progress: while it runs, the LiveKit
# monitor skips this participant's frames and holds their last result.
_NO_CHECK = {
    "check_in_progress": False,
    "check_id": None,
    "check_kind": None,
    "check_started_at": None,
    "check_deadline_at": None,
    "check_attempt": None,
}


def start_check(member, check_id, kind, started_at, deadline_at, attempt=1):
    """Mark a member's check (or its next attempt) as in progress. Times are
    unix seconds for the current attempt; its deadline caps the check."""
    member.update({
        "check_in_progress": True,
        "check_id": check_id,
        "check_kind": kind,
        "check_started_at": float(started_at),
        "check_deadline_at": float(deadline_at),
        "check_attempt": attempt,
    })


def end_check(member):
    """Clear a member's check; returns the check it ended, or None."""
    if not member.get("check_in_progress"):
        return None
    ended = {key: member.get(key) for key in _NO_CHECK}
    member.update(_NO_CHECK)
    return ended


def check_active(member, now=None):
    """In progress AND before its deadline. Past the deadline a check that
    never ended no longer counts as running (it is treated as failed)."""
    if not member or not member.get("check_in_progress"):
        return False
    deadline = member.get("check_deadline_at")
    now = time.time() if now is None else now
    return deadline is not None and now < deadline


def mask_phone(phone):
    """Display form of a phone: ****** + last 4 digits."""
    return f"******{(phone or '')[-4:]}"


def evict_expired():
    now = time.time()
    expired_ids = [
        room_id for room_id, room in ROOMS.items()
        if now - room["last_activity"] > ROOM_TTL_SECONDS
    ]
    for room_id in expired_ids:
        room = ROOMS.pop(room_id)
        for member_id in room["members"]:
            if _MEMBER_ROOMS.get(member_id) == room_id:
                del _MEMBER_ROOMS[member_id]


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


def join_room(
    room_id,
    member_id,
    phone,
    name,
    identity_verification_status="unavailable",
    gaze_verification_status="unavailable",
):
    room = _require_room(room_id)
    previous_room_id = _MEMBER_ROOMS.get(member_id)
    if previous_room_id and previous_room_id != room_id:
        previous_room = ROOMS.get(previous_room_id)
        if previous_room is not None:
            previous_room["members"].pop(member_id, None)
            previous_room["last_activity"] = time.time()

    now = time.time()
    member = room["members"].get(member_id)

    if member is None:
        room["members"][member_id] = {
            "member_id": member_id,
            "name": name,
            "phone_masked": mask_phone(phone),
            "identity_verification_status": identity_verification_status,
            "gaze_verification_status": gaze_verification_status,
            "state": "offline",
            "last_seen": now,
            "ws": None,
            **_NO_CHECK,
        }
    else:
        # Same person re-joining the room they are already in (a fresh call
        # token after a RED revocation, say): update the one entry in place
        # rather than adding a second, and drop it back to offline until the
        # new monitor socket connects.
        member["name"] = name
        member["phone_masked"] = mask_phone(phone)
        member["identity_verification_status"] = identity_verification_status
        member["gaze_verification_status"] = gaze_verification_status
        member["state"] = "offline"
        member["last_seen"] = now
        member["ws"] = None

    room["last_activity"] = now
    _MEMBER_ROOMS[member_id] = room_id
    return room


def leave_room(room_id, member_id):
    room = _require_room(room_id)
    room["members"].pop(member_id, None)
    if _MEMBER_ROOMS.get(member_id) == room_id:
        del _MEMBER_ROOMS[member_id]
    room["last_activity"] = time.time()


def snapshot(room_id):
    room = _require_room(room_id)
    now = time.time()
    result = []
    for member_id, member in room["members"].items():
        state = member["state"]
        if now - member["last_seen"] > MEMBER_STALE_SECONDS:
            state = "stale"
        result.append({
            "member_id": member_id,
            "name": member["name"],
            "phone_masked": member["phone_masked"],
            "identity_verification_status": member[
                "identity_verification_status"
            ],
            "gaze_verification_status": member["gaze_verification_status"],
            "state": state,
            "last_seen": member["last_seen"],
            "check_in_progress": check_active(member, now),
            "check_id": member.get("check_id") if check_active(member, now) else None,
            "check_deadline_at": (
                member.get("check_deadline_at") if check_active(member, now) else None
            ),
        })
    room["last_activity"] = now
    return result


async def broadcast(room_id, message, exclude_member_id=None):
    room = _require_room(room_id)
    room["last_activity"] = time.time()
    for member_id, member in list(room["members"].items()):
        if member_id == exclude_member_id or member["ws"] is None:
            continue
        try:
            await member["ws"].send_json(message)
        except Exception:
            member["ws"] = None
            member["state"] = "offline"
            member["last_seen"] = time.time()
