"""Re-check: a member presses the button on another member's tile; the server
issues a challenge privately to that member, and the presser sees only the
resulting badge (member_update). Mocked CV and encoder throughout."""
import time

import pytest
from fastapi.testclient import TestClient

import api.main as main
import escalation
import rooms
from _helpers import BASELINE, FRAME, encoding_at_distance, patch_encoder

# The re-check challenge in these tests is a regular one, so the pass/fail
# path is the familiar one; occlusion selection is covered elsewhere.
pytestmark = pytest.mark.usefixtures("regular_challenges")


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.delenv("DEBUG_METRICS", raising=False)
    monkeypatch.setattr(main, "MONITOR_POLL_SECONDS", 0.05)
    main.CALL_TOKENS.clear()
    main._RECHECK_LAST.clear()
    yield
    main.CALL_TOKENS.clear()
    main._RECHECK_LAST.clear()


@pytest.fixture
def client():
    return TestClient(main.app)


def _token(token, member_id, room_id, phone, name):
    main.CALL_TOKENS[token] = {
        "phone": phone, "member_id": member_id, "name": name,
        "room_id": room_id, "created": time.time(), "baseline": BASELINE,
        "tracker": escalation.EscalationTracker(),
        "challenge_prompt": None, "challenge_started_at": None, "revoked": False,
    }
    return token


def _room():
    room_id = rooms.create_room()
    rooms.join_room(room_id, "mid-ra", "9555500081", "Ria")
    rooms.join_room(room_id, "mid-rb", "9555500082", "Raj")
    _token("tok-a", "mid-ra", room_id, "9555500081", "Ria")
    _token("tok-b", "mid-rb", room_id, "9555500082", "Raj")
    return room_id


def _recheck(client, room_id, target, token="tok-b"):
    return client.post(f"/call/rooms/{room_id}/members/{target}/recheck",
                       headers={"Authorization": f"Bearer {token}"})


def _action(monkeypatch, performed):
    monkeypatch.setattr(main.cv_engine, "extract_landmarks", lambda frame: object())
    monkeypatch.setattr(main.cv_engine, "validate_prompt",
                        lambda prompt, seq, timestamps=None: performed and bool(seq))


def _connect_both(client):
    ws_a_cm = client.websocket_connect("/call/monitor?token=tok-a")
    ws_a = ws_a_cm.__enter__()
    assert ws_a.receive_json()["type"] == "room_snapshot"
    assert ws_a.receive_json()["type"] == "status"
    ws_b_cm = client.websocket_connect("/call/monitor?token=tok-b")
    ws_b = ws_b_cm.__enter__()
    assert ws_b.receive_json()["type"] == "room_snapshot"
    assert ws_b.receive_json()["type"] == "status"
    assert ws_a.receive_json()["member_id"] == "mid-rb"     # B came online
    return (ws_a_cm, ws_a), (ws_b_cm, ws_b)


def _close(*cms):
    for cm in cms:
        try:
            cm.__exit__(None, None, None)
        except Exception:
            pass


def test_recheck_challenges_the_target_privately_and_the_presser_sees_only_badges(client, monkeypatch):
    room_id = _room()
    (a_cm, ws_a), (b_cm, ws_b) = _connect_both(client)
    try:
        assert _recheck(client, room_id, "mid-ra").json() == {"ok": True}

        # A: yellow, then a challenge marked as a re-check.
        assert ws_a.receive_json()["state"] == "yellow"
        challenge = ws_a.receive_json()
        assert challenge["type"] == "challenge"
        assert challenge["reason"] == "recheck"

        # B: just A's badge going yellow -- no challenge, no prompt.
        update = ws_b.receive_json()
        assert update == {"type": "member_update", "member_id": "mid-ra", "name": "Ria",
                          "phone_masked": "******0081", "state": "yellow", "flag": None}

        _action(monkeypatch, True)
        patch_encoder(monkeypatch, encoding_at_distance(0.3))
        ws_a.send_json({"type": "challenge_response", "frames": [FRAME] * 10})
        assert ws_a.receive_json()["state"] == "green"
        assert ws_b.receive_json()["state"] == "green"
    finally:
        _close(b_cm, a_cm)


def test_failed_recheck_goes_red_and_the_presser_sees_red(client, monkeypatch):
    room_id = _room()
    (a_cm, ws_a), (b_cm, ws_b) = _connect_both(client)
    try:
        _recheck(client, room_id, "mid-ra")
        ws_a.receive_json()
        ws_a.receive_json()
        ws_b.receive_json()

        _action(monkeypatch, True)
        patch_encoder(monkeypatch, encoding_at_distance(0.8))   # someone else
        ws_a.send_json({"type": "challenge_response", "frames": [FRAME] * 10})
        status = ws_a.receive_json()
        assert (status["state"], status["detail"]) == ("red", "face_mismatch")
        assert ws_b.receive_json()["state"] == "red"
    finally:
        _close(b_cm, a_cm)
    assert main.CALL_TOKENS["tok-a"]["revoked"] is True


def test_a_recheck_is_not_counted_as_a_yellow_episode(client, monkeypatch):
    room_id = _room()
    (a_cm, ws_a), (b_cm, ws_b) = _connect_both(client)
    try:
        _recheck(client, room_id, "mid-ra")
        ws_a.receive_json()
        ws_a.receive_json()
        tracker = main.CALL_TOKENS["tok-a"]["tracker"]
        assert tracker.state == escalation.YELLOW
        assert tracker.yellow_episodes() == []
    finally:
        _close(b_cm, a_cm)


def test_recheck_is_refused_while_a_challenge_is_outstanding(client):
    room_id = _room()
    (a_cm, ws_a), (b_cm, ws_b) = _connect_both(client)
    try:
        assert _recheck(client, room_id, "mid-ra").status_code == 200
        ws_a.receive_json()
        ws_a.receive_json()
        main._RECHECK_LAST.clear()          # not the cooldown being tested
        response = _recheck(client, room_id, "mid-ra")
        assert (response.status_code, response.json()["detail"]) == (409, "recheck_not_available")
    finally:
        _close(b_cm, a_cm)


def test_recheck_cooldown_per_presser_and_target(client, monkeypatch):
    room_id = _room()
    (a_cm, ws_a), (b_cm, ws_b) = _connect_both(client)
    try:
        assert _recheck(client, room_id, "mid-ra").status_code == 200
        ws_a.receive_json()
        ws_a.receive_json()
        # Resolve the challenge so only the cooldown can refuse the next one.
        _action(monkeypatch, True)
        patch_encoder(monkeypatch, encoding_at_distance(0.3))
        ws_a.send_json({"type": "challenge_response", "frames": [FRAME] * 10})
        assert ws_a.receive_json()["state"] == "green"
        response = _recheck(client, room_id, "mid-ra")
        assert (response.status_code, response.json()["detail"]) == (429, "recheck_cooldown")
    finally:
        _close(b_cm, a_cm)


def test_recheck_after_a_yellow_flag_occlusion_failure_issues_another_occlusion_prompt(client, monkeypatch):
    """yellow_flag leaves the member yellow with nothing outstanding; a peer's
    re-check issues the next challenge, and it is an occlusion prompt (a
    different one) whenever occlusion prompts are available."""
    room_id = _room()
    (a_cm, ws_a), (b_cm, ws_b) = _connect_both(client)
    try:
        tracker = main.CALL_TOKENS["tok-a"]["tracker"]
        tracker.state = escalation.YELLOW
        tracker.recheck_failed = True
        main.CALL_TOKENS["tok-a"]["last_occlusion_prompt"] = "cover_left_eye"
        monkeypatch.setattr(main, "OCCLUSION_CHALLENGES_ENABLED", True)

        assert _recheck(client, room_id, "mid-ra").status_code == 200
        assert ws_a.receive_json()["state"] == "yellow"
        challenge = ws_a.receive_json()
        assert challenge["kind"] == "occlusion"
        assert challenge["prompt"] != "cover_left_eye"
        assert challenge["reason"] == "recheck"
    finally:
        _close(b_cm, a_cm)


def test_recheck_of_a_green_member_is_an_occlusion_prompt(client, monkeypatch):
    room_id = _room()
    (a_cm, ws_a), (b_cm, ws_b) = _connect_both(client)
    try:
        monkeypatch.setattr(main, "OCCLUSION_CHALLENGES_ENABLED", True)
        assert _recheck(client, room_id, "mid-ra").status_code == 200
        assert ws_a.receive_json()["state"] == "yellow"
        challenge = ws_a.receive_json()
        assert challenge["kind"] == "occlusion"
        assert challenge["reason"] == "recheck"
    finally:
        _close(b_cm, a_cm)


@pytest.mark.parametrize("target, status, detail", [
    ("mid-rb", 400, "cannot_recheck_self"),
    ("mid-nobody", 404, "member_not_found"),
])
def test_recheck_rejects_self_and_unknown_members(client, target, status, detail):
    room_id = _room()
    response = _recheck(client, room_id, target)
    assert (response.status_code, response.json()["detail"]) == (status, detail)


def test_recheck_needs_the_target_connected(client):
    room_id = _room()
    response = _recheck(client, room_id, "mid-ra")
    assert (response.status_code, response.json()["detail"]) == (409, "member_not_connected")


def test_recheck_needs_the_presser_in_the_room(client):
    room_id = _room()
    other_room = rooms.create_room()
    rooms.join_room(other_room, "mid-out", "9555500089", "Out")
    _token("tok-out", "mid-out", other_room, "9555500089", "Out")
    response = _recheck(client, room_id, "mid-ra", token="tok-out")
    assert (response.status_code, response.json()["detail"]) == (403, "not_room_member")


def test_recheck_unknown_room(client):
    _room()
    response = _recheck(client, "ZZZZZZ", "mid-ra")
    assert (response.status_code, response.json()["detail"]) == (404, "room_not_found")
