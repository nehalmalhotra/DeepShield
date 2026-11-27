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


# ── Integration branch: red removes the member from the media room ──────────

def test_red_schedules_removal_from_the_livekit_room(client, monkeypatch):
    import asyncio
    import escalation
    from _helpers import BASELINE, FRAME, encoding_at_distance, patch_encoder

    removed = []

    async def fake_remove(room_id, member_id):
        removed.append((room_id, member_id))

    monkeypatch.setattr(main, "_remove_from_livekit", fake_remove)
    monkeypatch.delenv("DEBUG_METRICS", raising=False)
    room_id = rooms.create_room()
    _add_member(room_id, "lk-red", "mid-lkred", "9555500101", "Lia")
    main.CALL_TOKENS["lk-red"].update({
        "baseline": BASELINE, "tracker": escalation.EscalationTracker(),
        "challenge_prompt": None, "challenge_started_at": None, "revoked": False,
    })
    patch_encoder(monkeypatch, encoding_at_distance(0.9))
    with client.websocket_connect("/call/monitor?token=lk-red") as ws:
        ws.receive_json()          # room_snapshot
        ws.receive_json()          # opening status
        for _ in range(escalation.TRIGGER_COUNT):
            ws.send_json({"type": "frame", "frame": FRAME})
            status = ws.receive_json()
        assert status["state"] == "red"
    for _ in range(50):
        if removed:
            break
        time.sleep(0.01)
    assert removed == [(room_id, "mid-lkred")]


def test_livekit_removal_is_a_no_op_without_a_server_api_url(monkeypatch):
    import asyncio

    monkeypatch.setattr(main, "LIVEKIT_API_URL", None)
    created = []
    monkeypatch.setattr(main.livekit_api, "LiveKitAPI",
                        lambda *a, **k: created.append(1))
    asyncio.run(main._remove_from_livekit("ROOM01", "mid-x"))
    assert created == []


def test_livekit_identity_is_the_deepshield_member_id(client):
    room_id = rooms.create_room()
    headers = _add_member(room_id, "lk-id", "mid-lkid", "9555500102", "Ida")
    response = client.post(f"/call/rooms/{room_id}/livekit-token", headers=headers)
    assert response.status_code == 200
    assert _claims(response)["sub"] == "mid-lkid"


# ── LiveKit Cloud ────────────────────────────────────────────────────────────

def test_livekit_cloud_token_points_the_browser_at_the_cloud_project(client, monkeypatch):
    monkeypatch.setattr(main, "settings", replace(
        main.settings,
        livekit_url="wss://proj-x.livekit.cloud",
        livekit_cloud=True,
        livekit_api_url="https://proj-x.livekit.cloud",
    ))
    room_id = rooms.create_room()
    headers = _add_member(room_id, "lk-cloud", "mid-cloud", "9555500199", "Cleo")
    response = client.post(f"/call/rooms/{room_id}/livekit-token", headers=headers)
    assert response.status_code == 200
    assert response.json()["server_url"] == "wss://proj-x.livekit.cloud"
    assert _claims(response)["sub"] == "mid-cloud"
    # The secret never leaves the backend.
    assert "unit-test-api-secret" not in response.text


def test_red_removal_uses_the_cloud_api_url(monkeypatch):
    import asyncio

    monkeypatch.setattr(main, "LIVEKIT_API_URL", "https://proj-x.livekit.cloud")
    monkeypatch.setattr(main, "settings", replace(
        main.settings, livekit_api_key="cloud-key", livekit_api_secret="cloud-secret",
    ))
    calls = []

    class FakeLiveKitAPI:
        def __init__(self, url, key, secret):
            calls.append((url, key, secret))
            self.room = self

        async def remove_participant(self, request):
            calls.append((request.room, request.identity))

        async def aclose(self):
            pass

    monkeypatch.setattr(main.livekit_api, "LiveKitAPI", FakeLiveKitAPI)
    asyncio.run(main._remove_from_livekit("ROOM01", "mid-x"))
    assert calls == [
        ("https://proj-x.livekit.cloud", "cloud-key", "cloud-secret"),
        ("ROOM01", "mid-x"),
    ]
