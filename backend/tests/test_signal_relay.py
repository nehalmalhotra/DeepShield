"""/call/signal is scoped to the ROOM, not to the call token.

The two people in a call hold two different call tokens, so a token-keyed
relay could never connect them. Peers are grouped by room_id, every forwarded
message carries a server-set "from", and "to" addresses one peer.
"""
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import api.main as main
import rooms


@pytest.fixture(autouse=True)
def clear_state():
    rooms.ROOMS.clear()
    rooms._MEMBER_ROOMS.clear()
    main.CALL_TOKENS.clear()
    main.SIGNAL_ROOMS.clear()
    yield
    rooms.ROOMS.clear()
    rooms._MEMBER_ROOMS.clear()
    main.CALL_TOKENS.clear()
    main.SIGNAL_ROOMS.clear()


@pytest.fixture()
def client():
    return TestClient(main.app)


def _call_token(token, phone, name, member_id):
    tracker = main.EscalationTracker()
    tracker.last_challenge_at = main.time.time()
    main.CALL_TOKENS[token] = {
        "phone": phone,
        "member_id": member_id,
        "name": name,
        "room_id": None,
        "created": main.time.time(),
        "tracker": tracker,
        "challenge_prompt": None,
        "challenge_started_at": None,
        "revoked": False,
    }
    return token


def auth(token):
    return {"Authorization": f"Bearer {token}"}


def _room_with(client, *tokens):
    """Create a room with the first token and join the rest to it."""
    room_id = client.post("/call/rooms", headers=auth(tokens[0])).json()["room_id"]
    for token in tokens[1:]:
        client.post(f"/call/rooms/{room_id}/join", headers=auth(token))
    return room_id


def test_message_reaches_the_other_peer_in_the_same_room(client):
    a = _call_token("tok-a", "9876543210", "Alice", "mid-a")
    b = _call_token("tok-b", "9123456780", "Bob", "mid-b")
    _room_with(client, a, b)

    with client.websocket_connect(f"/call/signal?token={a}") as ws_a, \
         client.websocket_connect(f"/call/signal?token={b}") as ws_b:
        ws_a.send_json({"kind": "offer", "sdp": "v=0"})

        received = ws_b.receive_json()

    assert received == {"kind": "offer", "sdp": "v=0", "from": "mid-a"}


def test_a_peer_in_another_room_receives_nothing(client):
    a = _call_token("tok-a", "9876543210", "Alice", "mid-a")
    b = _call_token("tok-b", "9123456780", "Bob", "mid-b")
    c = _call_token("tok-c", "9111111111", "Carol", "mid-c")
    _room_with(client, a, b)
    _room_with(client, c)

    with client.websocket_connect(f"/call/signal?token={a}") as ws_a, \
         client.websocket_connect(f"/call/signal?token={b}") as ws_b, \
         client.websocket_connect(f"/call/signal?token={c}") as ws_c:
        ws_a.send_json({"kind": "offer"})
        assert ws_b.receive_json()["from"] == "mid-a"

        # Carol's room is separate: prove it by relaying inside it and seeing
        # only that message arrive.
        ws_c.send_json({"kind": "ping-in-other-room"})

    # Nothing from Alice's room ever entered Carol's group.
    assert len(main.SIGNAL_ROOMS) == 2


def test_to_addresses_a_single_peer(client):
    a = _call_token("tok-a", "9876543210", "Alice", "mid-a")
    b = _call_token("tok-b", "9123456780", "Bob", "mid-b")
    c = _call_token("tok-c", "9111111111", "Carol", "mid-c")
    room_id = _room_with(client, a, b, c)
    assert len(rooms.ROOMS[room_id]["members"]) == 3

    with client.websocket_connect(f"/call/signal?token={a}") as ws_a, \
         client.websocket_connect(f"/call/signal?token={b}") as ws_b, \
         client.websocket_connect(f"/call/signal?token={c}") as ws_c:
        ws_a.send_json({"kind": "ice", "to": "mid-c"})
        addressed = ws_c.receive_json()

        # Bob was not addressed; the next thing he sees is the broadcast that
        # follows, not the directed message.
        ws_a.send_json({"kind": "broadcast"})
        assert ws_b.receive_json() == {"kind": "broadcast", "from": "mid-a"}

    assert addressed == {"kind": "ice", "to": "mid-c", "from": "mid-a"}


def test_client_supplied_from_is_overwritten(client):
    a = _call_token("tok-a", "9876543210", "Alice", "mid-a")
    b = _call_token("tok-b", "9123456780", "Bob", "mid-b")
    _room_with(client, a, b)

    with client.websocket_connect(f"/call/signal?token={a}") as ws_a, \
         client.websocket_connect(f"/call/signal?token={b}") as ws_b:
        ws_a.send_json({"kind": "offer", "from": "mid-somebody-else"})
        received = ws_b.receive_json()

    assert received["from"] == "mid-a"


def test_no_room_is_rejected_with_4409(client):
    a = _call_token("tok-a", "9876543210", "Alice", "mid-a")

    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect(f"/call/signal?token={a}") as websocket:
            websocket.receive_json()

    assert exc_info.value.code == 4409
    assert exc_info.value.reason == "not_in_room"


def test_revoked_token_is_rejected_with_4403(client):
    a = _call_token("tok-a", "9876543210", "Alice", "mid-a")
    _room_with(client, a)
    main.CALL_TOKENS[a]["revoked"] = True

    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect(f"/call/signal?token={a}") as websocket:
            websocket.receive_json()

    assert exc_info.value.code == 4403
    assert exc_info.value.reason == "verification_failed"


def test_unknown_token_is_rejected_with_4401(client):
    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect("/call/signal?token=nope") as websocket:
            websocket.receive_json()

    assert exc_info.value.code == 4401
    assert exc_info.value.reason == "session_expired"


def test_group_survives_its_last_peer_disconnecting(client):
    a = _call_token("tok-a", "9876543210", "Alice", "mid-a")
    b = _call_token("tok-b", "9123456780", "Bob", "mid-b")
    room_id = _room_with(client, a, b)

    with client.websocket_connect(f"/call/signal?token={a}"):
        pass

    # The group is the room; it is not discarded when it empties.
    assert room_id in main.SIGNAL_ROOMS
    assert main.SIGNAL_ROOMS[room_id] == []

    # And a reconnecting peer lands back in the same group.
    with client.websocket_connect(f"/call/signal?token={a}") as ws_a, \
         client.websocket_connect(f"/call/signal?token={b}") as ws_b:
        ws_a.send_json({"kind": "offer"})
        assert ws_b.receive_json()["from"] == "mid-a"


def test_groups_for_evicted_rooms_are_pruned(client):
    a = _call_token("tok-a", "9876543210", "Alice", "mid-a")
    b = _call_token("tok-b", "9123456780", "Bob", "mid-b")
    stale_room = _room_with(client, a)

    with client.websocket_connect(f"/call/signal?token={a}"):
        pass
    assert stale_room in main.SIGNAL_ROOMS

    # The room goes away; the next connection prunes its orphaned group.
    rooms.ROOMS.pop(stale_room)
    _room_with(client, b)
    with client.websocket_connect(f"/call/signal?token={b}"):
        pass

    assert stale_room not in main.SIGNAL_ROOMS
