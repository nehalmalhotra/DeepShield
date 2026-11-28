from dataclasses import replace
import time

import jwt
import pytest
from fastapi.testclient import TestClient

import api.main as main
import rooms


@pytest.fixture()
def client(monkeypatch):
    rooms.ROOMS.clear()
    rooms._MEMBER_ROOMS.clear()
    main.CALL_TOKENS.clear()
    monkeypatch.setattr(
        main,
        "settings",
        replace(
            main.settings,
            livekit_url="ws://127.0.0.1:7880",
            livekit_api_key="unit-test-api-key",
            livekit_api_secret="unit-test-api-secret",
        ),
    )

    async def monitoring_started(_room_id):
        return None

    monkeypatch.setattr(
        main.livekit_monitoring.livekit_monitoring,
        "ensure_room_started",
        monitoring_started,
    )
    with TestClient(main.app) as test_client:
        yield test_client
    rooms.ROOMS.clear()
    rooms._MEMBER_ROOMS.clear()
    main.CALL_TOKENS.clear()


def _add_member(room_id, token, member_id, phone, name):
    call_session = {
        "phone": phone,
        "member_id": member_id,
        "name": name,
        "room_id": room_id,
        "created": time.time(),
    }
    main.CALL_TOKENS[token] = call_session
    rooms.join_room(room_id, member_id, phone, name)
    return {"Authorization": f"Bearer {token}"}


def _claims(response):
    return jwt.decode(
        response.json()["token"],
        options={"verify_signature": False},
        algorithms=["HS256"],
    )


def test_livekit_token_requires_call_authentication(client):
    response = client.post("/call/rooms/ABC123/livekit-token")

    assert response.status_code == 401


def test_nonmember_cannot_get_a_room_token(client):
    room_id = rooms.create_room()
    _add_member(room_id, "owner-token", "member-owner", "9000000001", "Owner")
    outsider_headers = _add_member(
        rooms.create_room(), "outsider-token", "member-outsider",
        "9000000002", "Outsider",
    )

    response = client.post(
        f"/call/rooms/{room_id}/livekit-token",
        headers=outsider_headers,
    )

    assert response.status_code == 403
    assert response.json() == {"detail": "not_room_member"}


def test_member_cannot_request_a_token_for_another_room(client):
    first_room = rooms.create_room()
    second_room = rooms.create_room()
    member_headers = _add_member(
        first_room, "member-token", "member-one", "9000000003", "Member"
    )
    _add_member(
        second_room, "other-owner-token", "member-two", "9000000004", "Other"
    )

    response = client.post(
        f"/call/rooms/{second_room}/livekit-token",
        headers=member_headers,
    )

    assert response.status_code == 403
    assert response.json() == {"detail": "not_room_member"}


def test_token_uses_server_member_identity_and_restrictive_room_grants(client):
    room_id = rooms.create_room()
    headers = _add_member(
        room_id, "member-token", "stable-member-1", "9000000005", "Alice"
    )

    response = client.post(
        f"/call/rooms/{room_id}/livekit-token",
        headers=headers,
        json={"participant_id": "forged-member", "identity": "forged-identity"},
    )

    assert response.status_code == 200
    assert set(response.json()) == {"server_url", "token", "expires_in"}
    assert response.json()["server_url"] == "ws://127.0.0.1:7880"
    assert response.json()["expires_in"] == main.LIVEKIT_TOKEN_TTL_SECONDS
    claims = _claims(response)
    grants = claims["video"]
    assert claims["sub"] == "stable-member-1"
    assert claims["name"] == "Alice"
    assert grants["room"] == room_id
    assert grants["roomJoin"] is True
    assert grants["canPublish"] is True
    assert grants["canSubscribe"] is True
    assert grants["canPublishData"] is False
    assert grants["canPublishSources"] == ["camera", "microphone"]
    assert grants.get("roomAdmin", False) is False
    assert grants.get("roomCreate", False) is False
    assert grants.get("roomList", False) is False
    assert grants.get("roomRecord", False) is False
    assert claims["exp"] - int(time.time()) <= main.LIVEKIT_TOKEN_TTL_SECONDS


def test_two_members_receive_distinct_server_identities(client):
    room_id = rooms.create_room()
    alice_headers = _add_member(
        room_id, "alice-token", "member-alice", "9000000006", "Alice"
    )
    bob_headers = _add_member(
        room_id, "bob-token", "member-bob", "9000000007", "Bob"
    )

    alice = client.post(
        f"/call/rooms/{room_id}/livekit-token",
        headers=alice_headers,
    )
    bob = client.post(
        f"/call/rooms/{room_id}/livekit-token",
        headers=bob_headers,
    )

    assert _claims(alice)["sub"] == "member-alice"
    assert _claims(bob)["sub"] == "member-bob"
    assert _claims(alice)["sub"] != _claims(bob)["sub"]


def test_livekit_token_endpoint_fails_when_development_is_unconfigured(
    client,
    monkeypatch,
):
    room_id = rooms.create_room()
    headers = _add_member(
        room_id, "member-token", "member-one", "9000000008", "Member"
    )
    monkeypatch.setattr(
        main,
        "settings",
        replace(
            main.settings,
            livekit_url=None,
            livekit_api_key=None,
            livekit_api_secret=None,
        ),
    )

    response = client.post(
        f"/call/rooms/{room_id}/livekit-token",
        headers=headers,
    )

    assert response.status_code == 503
    assert response.json() == {"detail": "livekit_not_configured"}


def test_livekit_token_endpoint_fails_closed_when_monitoring_worker_cannot_start(
    client,
    monkeypatch,
):
    room_id = rooms.create_room()
    headers = _add_member(
        room_id, "member-token", "member-one", "9000000009", "Member"
    )

    async def fail_to_start(_room_id):
        raise main.livekit_monitoring.LiveKitMonitoringUnavailable(
            "server_side_media_monitor_unavailable"
        )

    monkeypatch.setattr(
        main.livekit_monitoring.livekit_monitoring,
        "ensure_room_started",
        fail_to_start,
    )
    response = client.post(
        f"/call/rooms/{room_id}/livekit-token",
        headers=headers,
    )

    assert response.status_code == 503
    assert response.json() == {
        "detail": "server_side_media_monitor_unavailable",
    }
