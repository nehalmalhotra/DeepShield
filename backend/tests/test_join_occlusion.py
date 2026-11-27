"""The join check's occlusion prompt (/call/join-verify -> /call/join-occlusion),
the neutral refusal, and the join attempt limit.

No real faces or hands: the encoder and the occlusion evaluator are faked
exactly as in test_occlusion_challenges.py (occlusion_cv: frames named
"clear-*" show a face and no hand, "hand-*" a face with a hand over it).
"""
import csv
import logging
import time

import pytest
from fastapi.testclient import TestClient

import api.main as main
import escalation
import rooms
import sessions
from _helpers import BASELINE, FRAME, encoding_at_distance, patch_encoder
from auth_jwt import issue_token
from test_occlusion_challenges import FRAMES, _FakeEvaluator, occlusion_cv  # noqa: F401

PHONE = "9444400041"
OTHER_PHONE = "9444400042"
REFUSED = {"ok": False, "detail": "verification_failed", "message": "Couldn't verify, try again"}


@pytest.fixture(autouse=True)
def setup(monkeypatch):
    monkeypatch.setattr(main, "OCCLUSION_CHALLENGES_ENABLED", True)
    monkeypatch.setattr(escalation, "OCCLUSION_FAILURE_ACTION", escalation.OCCLUSION_FAILURE_YELLOW_FLAG)
    monkeypatch.delenv("DEBUG_METRICS", raising=False)
    for phone, name, mid in ((PHONE, "Dana", "mid-join-0041"), (OTHER_PHONE, "Eli", "mid-join-0042")):
        fields = {"name": name, "face_encoding": list(BASELINE), "member_id": mid}
        if main.users_collection.find_one({"phone": phone}) is None:
            main.users_collection.insert_one({"phone": phone, **fields})
        else:
            main.users_collection.update_one({"phone": phone}, {"$set": fields})
    main.CALL_TOKENS.clear()
    rooms.ROOMS.clear()
    rooms._MEMBER_ROOMS.clear()
    yield
    main.CALL_TOKENS.clear()
    rooms.ROOMS.clear()
    rooms._MEMBER_ROOMS.clear()


@pytest.fixture()
def client():
    return TestClient(main.app)


def _headers(phone=PHONE):
    return {"Authorization": f"Bearer {issue_token(phone, 'x')}"}


def _gaze(phone=PHONE):
    session_id, session = sessions.create_gaze_session(phone=phone, dot_count=2)
    for i in range(2):
        sessions.record_gaze_result(session, i, True)
    return session_id


def _verify(client, monkeypatch, phone=PHONE, distance=0.3):
    patch_encoder(monkeypatch, encoding_at_distance(distance))
    return client.post("/call/join-verify", headers=_headers(phone), json={
        "frames": [FRAME] * 3, "gaze_session_id": _gaze(phone),
    }).json()


def _answer(client, join_id, frames=FRAMES, phone=PHONE):
    return client.post("/call/join-occlusion", headers=_headers(phone),
                       json={"join_id": join_id, "frames": frames})


# ── Step 1: a passed gaze + face match issues one occlusion prompt ───────────

def test_join_verify_issues_one_random_occlusion_prompt(client, monkeypatch):
    body = _verify(client, monkeypatch)
    assert body["ok"] is True
    assert body["step"] == "occlusion"
    assert "call_token" not in body and main.CALL_TOKENS == {}
    challenge = body["challenge"]
    assert challenge["prompt"] in main.OCCLUSION_PROMPTS
    assert challenge["kind"] == "occlusion"
    assert challenge["reason"] == "join"
    assert challenge["timeout_seconds"] == main.CHALLENGE_TIMEOUT_SECONDS == 20.0
    assert challenge["duration_seconds"] == main.OCCLUSION_CAPTURE_SECONDS
    assert challenge["instruction"] == main.OCCLUSION_PROMPTS[challenge["prompt"]]
    assert main.JOIN_CHECKS[body["join_id"]]["prompt"] == challenge["prompt"]


def test_prompts_are_random(client, monkeypatch):
    seen = set()
    for _ in range(12):
        main.JOIN_ATTEMPTS.clear()
        seen.add(_verify(client, monkeypatch)["challenge"]["prompt"])
    assert len(seen) > 1


def test_a_failed_face_match_issues_no_prompt(client, monkeypatch):
    body = _verify(client, monkeypatch, distance=0.8)
    assert body == REFUSED
    assert main.JOIN_CHECKS == {}


def test_with_occlusion_prompts_disabled_the_token_comes_straight_away(client, monkeypatch):
    monkeypatch.setattr(main, "OCCLUSION_CHALLENGES_ENABLED", False)
    body = _verify(client, monkeypatch)
    assert set(body) == {"ok", "call_token"}


# ── Step 2: the answer ───────────────────────────────────────────────────────

def test_passed_occlusion_issues_a_green_token(client, monkeypatch, occlusion_cv):
    body = _verify(client, monkeypatch)
    prompt = body["challenge"]["prompt"]
    answer = _answer(client, body["join_id"]).json()
    assert set(answer) == {"ok", "call_token"} and answer["ok"] is True

    session = main.CALL_TOKENS[answer["call_token"]]
    assert session["tracker"].state == escalation.GREEN
    assert session["tracker"].flag() is None
    assert session["last_occlusion_prompt"] == prompt
    assert PHONE not in main.JOIN_ATTEMPTS          # a full pass clears the count
    # Face match only on frames with no hand in view, as in-call.
    assert occlusion_cv["face_checked"]
    assert all(name.startswith("clear-") for name in occlusion_cv["face_checked"])


def test_failed_occlusion_with_yellow_flag_joins_yellow_and_flagged(client, monkeypatch, occlusion_cv):
    monkeypatch.setattr(_FakeEvaluator, "action_passes", False)
    body = _verify(client, monkeypatch)
    answer = _answer(client, body["join_id"]).json()

    # Indistinguishable from a pass for the person joining.
    assert set(answer) == {"ok", "call_token"} and answer["ok"] is True
    tracker = main.CALL_TOKENS[answer["call_token"]]["tracker"]
    assert tracker.state == escalation.YELLOW
    assert tracker.flag() == escalation.FLAG_RECHECK_FAILED
    assert tracker.challenge_pending is False
    assert len(tracker.yellow_episodes()) == 1
    assert PHONE in main.JOIN_ATTEMPTS               # not a full pass


@pytest.mark.parametrize("why", ["action", "face"])
def test_failed_occlusion_with_red_refuses_the_join(client, monkeypatch, occlusion_cv, why, caplog):
    caplog.set_level(logging.INFO, logger="deepshield")
    monkeypatch.setattr(escalation, "OCCLUSION_FAILURE_ACTION", escalation.OCCLUSION_FAILURE_RED)
    body = _verify(client, monkeypatch)
    if why == "action":
        monkeypatch.setattr(_FakeEvaluator, "action_passes", False)
        expected = "action_failed"
    else:
        patch_encoder(monkeypatch, encoding_at_distance(0.8))
        expected = "face_mismatch"
    answer = _answer(client, body["join_id"]).json()
    assert answer == REFUSED
    assert main.CALL_TOKENS == {}
    assert any(r.getMessage().endswith(f"occlusion:{expected}") for r in caplog.records)


def test_an_answer_after_the_deadline_is_a_timeout(client, monkeypatch, occlusion_cv, caplog):
    caplog.set_level(logging.INFO, logger="deepshield")
    monkeypatch.setattr(escalation, "OCCLUSION_FAILURE_ACTION", escalation.OCCLUSION_FAILURE_RED)
    body = _verify(client, monkeypatch)
    main.JOIN_CHECKS[body["join_id"]]["issued_at"] -= main.CHALLENGE_TIMEOUT_SECONDS + 1
    assert _answer(client, body["join_id"]).json() == REFUSED
    assert any(r.getMessage().endswith("occlusion:timeout") for r in caplog.records)


def test_the_join_id_is_single_use(client, monkeypatch, occlusion_cv):
    body = _verify(client, monkeypatch)
    assert _answer(client, body["join_id"]).json()["ok"] is True
    assert _answer(client, body["join_id"]).json() == REFUSED


def test_an_unknown_join_id_is_refused(client):
    assert _answer(client, "nope").json() == REFUSED


def test_another_users_join_id_is_403_and_not_consumed(client, monkeypatch, occlusion_cv):
    body = _verify(client, monkeypatch)
    response = _answer(client, body["join_id"], phone=OTHER_PHONE)
    assert response.status_code == 403
    assert body["join_id"] in main.JOIN_CHECKS
    assert _answer(client, body["join_id"]).json()["ok"] is True


def test_every_refusal_is_the_same_neutral_response(client, monkeypatch, occlusion_cv):
    monkeypatch.setattr(escalation, "OCCLUSION_FAILURE_ACTION", escalation.OCCLUSION_FAILURE_RED)
    refusals = []
    # gaze
    refusals.append(client.post("/call/join-verify", headers=_headers(), json={
        "frames": [FRAME] * 3, "gaze_session_id": "missing"}).json())
    main.JOIN_ATTEMPTS.clear()
    # face
    refusals.append(_verify(client, monkeypatch, distance=0.8))
    main.JOIN_ATTEMPTS.clear()
    # occlusion
    body = _verify(client, monkeypatch)
    monkeypatch.setattr(_FakeEvaluator, "action_passes", False)
    refusals.append(_answer(client, body["join_id"]).json())
    assert refusals == [REFUSED] * 3


# ── Calibration rows ─────────────────────────────────────────────────────────

def test_join_check_writes_a_join_result_row(client, monkeypatch, occlusion_cv, tmp_path):
    path = tmp_path / "cal.csv"
    monkeypatch.setenv("CALIBRATION_LOG", "1")
    monkeypatch.setenv("CALIBRATION_LOG_PATH", str(path))
    monkeypatch.setenv("CALIBRATION_TRIAL", "occlusion")
    body = _verify(client, monkeypatch)
    prompt = body["challenge"]["prompt"]
    _answer(client, body["join_id"])

    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    results = [r for r in rows if r["result"]]
    assert [(r["source"], r["prompt"], r["result"], r["trial"]) for r in results] == [
        ("join", prompt, "passed", "occlusion"),
    ]
    occlusion_frames = [r for r in rows if not r["result"] and r["prompt"] == prompt]
    assert occlusion_frames and all(r["source"] == "join" for r in occlusion_frames)
    face_match_frames = [r for r in rows if not r["result"] and not r["prompt"]]
    assert len(face_match_frames) == 3


# ── Attempt limit ────────────────────────────────────────────────────────────

def test_three_attempts_then_a_cooldown(client, monkeypatch):
    for _ in range(escalation.JOIN_MAX_ATTEMPTS):
        assert _verify(client, monkeypatch, distance=0.8) == REFUSED
    response = client.post("/call/join-verify", headers=_headers(), json={
        "frames": [FRAME] * 3, "gaze_session_id": _gaze()})
    assert response.status_code == 429
    assert response.json() == {"detail": "join_cooldown"}
    retry_after = int(response.headers["Retry-After"])
    assert 0 < retry_after <= escalation.JOIN_COOLDOWN_SECONDS


def test_the_cooldown_ends(client, monkeypatch):
    for _ in range(escalation.JOIN_MAX_ATTEMPTS):
        _verify(client, monkeypatch, distance=0.8)
    main.JOIN_ATTEMPTS[PHONE]["cooldown_until"] = time.time() - 1
    assert _verify(client, monkeypatch)["ok"] is True


def test_attempts_outside_the_window_do_not_count(client, monkeypatch):
    for _ in range(escalation.JOIN_MAX_ATTEMPTS - 1):
        _verify(client, monkeypatch, distance=0.8)
    record = main.JOIN_ATTEMPTS[PHONE]
    record["attempts"] = [t - escalation.JOIN_ATTEMPT_WINDOW_SECONDS - 1 for t in record["attempts"]]
    _verify(client, monkeypatch, distance=0.8)
    assert _verify(client, monkeypatch)["ok"] is True   # only 2 inside the window so far


def test_the_limit_is_per_user(client, monkeypatch):
    for _ in range(escalation.JOIN_MAX_ATTEMPTS):
        _verify(client, monkeypatch, distance=0.8)
    assert _verify(client, monkeypatch, phone=OTHER_PHONE)["ok"] is True


def test_a_full_pass_clears_the_count(client, monkeypatch, occlusion_cv):
    for _ in range(escalation.JOIN_MAX_ATTEMPTS - 1):
        _verify(client, monkeypatch, distance=0.8)
    body = _verify(client, monkeypatch)        # the third attempt passes fully
    assert _answer(client, body["join_id"]).json()["ok"] is True
    assert _verify(client, monkeypatch)["ok"] is True


def test_using_someone_elses_gaze_session_is_not_an_attempt(client):
    foreign = _gaze(OTHER_PHONE)
    for _ in range(escalation.JOIN_MAX_ATTEMPTS + 1):
        response = client.post("/call/join-verify", headers=_headers(), json={
            "frames": [], "gaze_session_id": foreign})
        assert response.status_code == 403
    assert PHONE not in main.JOIN_ATTEMPTS


def test_the_limit_constants_live_in_escalation():
    assert escalation.JOIN_MAX_ATTEMPTS == 3
    assert escalation.JOIN_ATTEMPT_WINDOW_SECONDS == 600.0
    assert escalation.JOIN_COOLDOWN_SECONDS > 0


# ── In the room: flag shown to others; re-check is an occlusion prompt ──────

def test_a_flagged_join_shows_re_check_failed_to_others_and_recheck_is_occlusion(
        client, monkeypatch, occlusion_cv):
    monkeypatch.setattr(_FakeEvaluator, "action_passes", False)
    body = _verify(client, monkeypatch)
    join_prompt = body["challenge"]["prompt"]
    flagged = _answer(client, body["join_id"]).json()["call_token"]
    monkeypatch.setattr(_FakeEvaluator, "action_passes", True)
    main.JOIN_ATTEMPTS.clear()
    other_body = _verify(client, monkeypatch, phone=OTHER_PHONE)
    other = _answer(client, other_body["join_id"], phone=OTHER_PHONE).json()["call_token"]

    room_id = client.post("/call/rooms", headers={"Authorization": f"Bearer {other}"}).json()["room_id"]
    client.post(f"/call/rooms/{room_id}/join", headers={"Authorization": f"Bearer {flagged}"})

    monkeypatch.setattr(main, "MONITOR_POLL_SECONDS", 0.05)
    with client.websocket_connect(f"/call/monitor?token={other}") as ws_other:
        assert ws_other.receive_json()["type"] == "room_snapshot"
        assert ws_other.receive_json()["state"] == "green"
        with client.websocket_connect(f"/call/monitor?token={flagged}") as ws_flagged:
            snapshot = ws_flagged.receive_json()
            assert snapshot["type"] == "room_snapshot"
            opening = ws_flagged.receive_json()
            assert opening["state"] == "yellow"          # no challenge follows

            update = ws_other.receive_json()
            assert update["type"] == "member_update"
            assert (update["member_id"], update["state"], update["flag"]) == (
                "mid-join-0041", "yellow", "recheck_failed")

            response = client.post(
                f"/call/rooms/{room_id}/members/mid-join-0041/recheck",
                headers={"Authorization": f"Bearer {other}"})
            assert response.status_code == 200
            assert ws_flagged.receive_json()["state"] == "yellow"
            challenge = ws_flagged.receive_json()
            assert challenge["type"] == "challenge"
            assert challenge["kind"] == "occlusion"
            assert challenge["reason"] == "recheck"
            assert challenge["prompt"] != join_prompt
