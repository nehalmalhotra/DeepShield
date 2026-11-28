"""Every `challenge` message carries its own deadline.

A client must not have to hardcode the timeout or guess how long to record:
the message states the server's CHALLENGE_TIMEOUT_SECONDS and the capture
duration for that specific prompt.
"""
import pytest
from fastapi.testclient import TestClient

import api.main as main
import rooms
import sessions
from validators.thresholds import THRESHOLDS


@pytest.fixture(autouse=True)
def clear_tokens():
    main.CALL_TOKENS.clear()
    rooms.ROOMS.clear()
    rooms._MEMBER_ROOMS.clear()
    yield
    main.CALL_TOKENS.clear()
    rooms.ROOMS.clear()
    rooms._MEMBER_ROOMS.clear()


@pytest.fixture(autouse=True)
def choose_facial_challenge(monkeypatch):
    monkeypatch.setattr(
        main, "_select_live_challenge_prompt", lambda _session: "blink_smile",
    )


@pytest.fixture()
def client():
    return TestClient(main.app)


def _call_token(token="timing-test-token"):
    tracker = main.EscalationTracker()
    room_id = rooms.create_room()
    rooms.join_room(room_id, "mid-timing", "9876543210", "Alice")
    main.CALL_TOKENS[token] = {
        "phone": "9876543210",
        "member_id": "mid-timing",
        "name": "Alice",
        "room_id": room_id,
        "created": main.time.time(),
        "tracker": tracker,
        "challenge_prompt": None,
        "challenge_started_at": None,
        "next_challenge_at": main.time.time(),
        "revoked": False,
    }
    return token


def test_challenge_message_carries_timeout_and_duration(client, monkeypatch):
    monkeypatch.setattr(main, "CHALLENGE_TIMEOUT_SECONDS", 17.5)
    token = _call_token()

    with client.websocket_connect(f"/call/monitor?token={token}") as websocket:
        websocket.receive_json()
        websocket.receive_json()
        assert websocket.receive_json()["state"] == "unknown"

        challenge = websocket.receive_json()

    assert challenge["type"] == "challenge"
    assert challenge["prompt"] in sessions.PROMPTS
    assert challenge["timeout_seconds"] == 17.5
    assert challenge["duration_seconds"] == main.challenge_duration_seconds(challenge["prompt"])
    assert challenge["duration_seconds"] > 0


def test_reissued_challenge_on_reconnect_carries_the_same_fields(client, monkeypatch):
    monkeypatch.setattr(main, "CHALLENGE_TIMEOUT_SECONDS", 20.0)
    token = _call_token()

    with client.websocket_connect(f"/call/monitor?token={token}") as websocket:
        websocket.receive_json()
        websocket.receive_json()
        websocket.receive_json()
        first = websocket.receive_json()

    with client.websocket_connect(f"/call/monitor?token={token}") as websocket:
        websocket.receive_json()
        websocket.receive_json()
        assert websocket.receive_json()["state"] == "unknown"
        reissued = websocket.receive_json()

    # Identical but for remaining_seconds, which has ticked down (see
    # test_remaining_seconds_counts_down_across_a_reconnect).
    assert {k: v for k, v in reissued.items() if k != "remaining_seconds"} ==            {k: v for k, v in first.items() if k != "remaining_seconds"}
    assert reissued["remaining_seconds"] <= first["remaining_seconds"]


def test_duration_comes_from_the_cv_engine_thresholds_when_it_has_one():
    # Time-based prompts: the CV engine's own duration, in seconds.
    assert main.challenge_duration_seconds("smile_hold_2sec") == 2.0
    assert main.challenge_duration_seconds("blink_hold_3sec") == 3.0
    assert main.challenge_duration_seconds("continuous_blink_5sec") == 5.0
    assert main.challenge_duration_seconds("slow_smile") == \
        THRESHOLDS["slow_smile"]["duration"] / 1000.0

    # Everything else: the discrete-action default.
    assert main.challenge_duration_seconds("blink_smile") == main.DEFAULT_CHALLENGE_DURATION_SECONDS
    assert main.challenge_duration_seconds("nod_smile_together") == main.DEFAULT_CHALLENGE_DURATION_SECONDS


def test_every_prompt_has_a_usable_duration():
    for prompt in sessions.PROMPTS:
        assert main.challenge_duration_seconds(prompt) > 0


def test_remaining_seconds_equals_timeout_on_first_issue(client, monkeypatch):
    monkeypatch.setattr(main, "CHALLENGE_TIMEOUT_SECONDS", 20.0)
    token = _call_token()

    with client.websocket_connect(f"/call/monitor?token={token}") as websocket:
        websocket.receive_json()
        websocket.receive_json()
        websocket.receive_json()
        challenge = websocket.receive_json()

    assert challenge["remaining_seconds"] == 20.0
    assert challenge["timeout_seconds"] == 20.0


def test_remaining_seconds_counts_down_across_a_reconnect(client, monkeypatch):
    monkeypatch.setattr(main, "CHALLENGE_TIMEOUT_SECONDS", 20.0)
    token = _call_token()

    with client.websocket_connect(f"/call/monitor?token={token}") as websocket:
        websocket.receive_json()
        websocket.receive_json()
        websocket.receive_json()
        assert websocket.receive_json()["remaining_seconds"] == 20.0

    # Five seconds pass while disconnected.
    real_time = main.time.time
    monkeypatch.setattr(main.time, "time", lambda: real_time() + 5.0)

    with client.websocket_connect(f"/call/monitor?token={token}") as websocket:
        websocket.receive_json()
        websocket.receive_json()
        assert websocket.receive_json()["state"] == "unknown"
        reissued = websocket.receive_json()

    assert reissued["type"] == "challenge"
    # The window is unchanged; what is LEFT of it is not.
    assert reissued["timeout_seconds"] == 20.0
    assert reissued["remaining_seconds"] == pytest.approx(15.0, abs=0.5)


def test_remaining_seconds_never_goes_negative(monkeypatch):
    monkeypatch.setattr(main, "CHALLENGE_TIMEOUT_SECONDS", 20.0)

    message = main.challenge_message("blink_smile", started_at=main.time.time() - 500)

    assert message["remaining_seconds"] == 0.0
