"""Enrollment action prompts: late reveal, a server-enforced response window,
a new action on retry, at most 2 attempts per step, and a development-only
Skip that can never produce a pass."""
import logging
import time

import pytest
from fastapi.testclient import TestClient

import api.main as main
import sessions
from auth_jwt import issue_token
from test_support import reveal_for_verify
from tests.test_enrollment_commit import PHONE, _setup_enrollment


def _verify(session_id, index, timing, frames=None, received_ms=None, **overrides):
    frames = frames or [f"step-{index}-frame-{n}" for n in range(len(timing["monotonic_timestamps"]))]
    kwargs = dict(timing)
    kwargs.update(overrides)
    return main._do_verify_prompt(
        PHONE, session_id, index, frames, [], [], [], None,
        received_ms=received_ms, **kwargs,
    )


def _reveal_raw(session_id, index):
    revealed = main._do_reveal(session_id, index, PHONE)
    assert "error" not in revealed, revealed
    return revealed


@pytest.fixture
def enrollment(monkeypatch):
    def make(liveness=None, prompts=None, embeddings=None):
        session_id, session, collection = _setup_enrollment(
            monkeypatch,
            document={"phone": PHONE, "name": "Example"},
            embeddings=embeddings or [[0.0] * 128] * 6,
            liveness=liveness,
            prompts=prompts,
        )
        created.append(session_id)
        return session_id, session, collection

    created = []
    yield make
    for session_id in created:
        sessions.SESSIONS.pop(session_id, None)


# ── late reveal ─────────────────────────────────────────────────────────────

def test_the_challenge_does_not_disclose_any_action(enrollment, monkeypatch):
    monkeypatch.setattr(
        main.users_collection, "find_one",
        lambda _query: {"phone": PHONE, "member_id": "member-test"}, raising=False,
    )
    session_id, session, _ = enrollment()
    challenge = main._do_challenge(PHONE)
    sessions.SESSIONS.pop(challenge["session_id"], None)

    assert "prompts" not in challenge
    assert challenge["prompt_count"] == 3
    assert challenge["countdown_seconds"] == 3
    assert challenge["max_attempts"] == 2
    text = str(challenge)
    assert not any(prompt in text for prompt in sessions.PROMPTS)


def test_reveal_names_the_action_and_records_the_server_time(enrollment):
    session_id, session, _ = enrollment()
    before = time.time() * 1000
    revealed = _reveal_raw(session_id, 0)

    assert revealed["prompt"] == session["prompts"][0]
    assert revealed["instruction"]
    assert revealed["attempt"] == 1
    assert revealed["response_window_ms"] == sessions.action_response_window_ms(revealed["prompt"])
    assert session["action_revealed_at"][0] >= before


# ── response window, enforced server-side ───────────────────────────────────

def test_a_verify_received_after_the_window_and_grace_fails(enrollment):
    session_id, session, _ = enrollment()
    timing = reveal_for_verify(main, PHONE, session_id, 0, 3)
    revealed_at = session["action_revealed_at"][0]
    late = revealed_at + session["action_window_ms"][0] + sessions.ACTION_NETWORK_GRACE_MS + 1

    result = _verify(session_id, 0, timing, received_ms=late)

    assert result["ok"] is False
    assert result["detail"] == "response_window_expired"
    assert result["attempts_remaining"] == 1
    assert session["prompt_results_by_index"][0]["ok"] is False


def test_a_verify_inside_the_grace_is_still_accepted(enrollment):
    session_id, session, _ = enrollment()
    timing = reveal_for_verify(main, PHONE, session_id, 0, 3)
    revealed_at = session["action_revealed_at"][0]
    just_in = revealed_at + session["action_window_ms"][0] + sessions.ACTION_NETWORK_GRACE_MS - 1

    assert _verify(session_id, 0, timing, received_ms=just_in)["ok"] is True


def test_the_http_endpoint_stamps_the_deadline_with_server_time(enrollment):
    session_id, session, _ = enrollment()
    timing = reveal_for_verify(main, PHONE, session_id, 0, 3)
    # The user (or a replaying client) took far too long.
    session["action_revealed_at"][0] -= 60_000

    response = TestClient(main.app).post(
        "/enroll/verify-prompt",
        headers={"Authorization": f"Bearer {issue_token(PHONE)}"},
        json={
            "session_id": session_id, "prompt_index": 0,
            "frames": ["a", "b", "c"], "timestamps": [0, 140, 280],
            "monitor_frames": [], "monitor_timestamps": [], "reveal_shown_at": None,
            **timing,
        },
    )
    assert response.json()["detail"] == "response_window_expired"


@pytest.mark.parametrize("offsets, why", [
    ([-1000.0, 0.0, 140.0], "captured before the reveal arrived"),
    ([0.0, 2000.0, 4600.0], "captured after the window"),
])
def test_frames_captured_outside_the_window_fail(enrollment, offsets, why):
    session_id, session, _ = enrollment()
    timing = reveal_for_verify(main, PHONE, session_id, 0, 3)
    # The server saw ~4 s pass: inside window + grace, so only the frame
    # times can fail this verify.
    session["action_revealed_at"][0] -= 4000
    reveal_mono = timing["reveal_received_monotonic_ms"]
    timing["monotonic_timestamps"] = [reveal_mono + offset for offset in offsets]

    result = _verify(session_id, 0, timing)
    assert result["detail"] == "frames_outside_response_window", why


def test_frames_cannot_claim_more_time_than_the_server_saw_pass(enrollment):
    """In-window by the client's own clock, but the client claims 3 s of
    capture although the server revealed the action only 0.5 s ago."""
    session_id, session, _ = enrollment()
    revealed = _reveal_raw(session_id, 0)
    session["action_revealed_at"][0] = time.time() * 1000 - 500
    timing = {
        "attempt_number": revealed["attempt"],
        "reveal_received_monotonic_ms": 1000.0,
        "monotonic_timestamps": [1000.0, 2000.0, 4000.0],
    }
    assert _verify(session_id, 0, timing)["detail"] == "frames_outside_response_window"


def test_a_verify_without_capture_timing_fails(enrollment):
    session_id, _, _ = enrollment()
    timing = reveal_for_verify(main, PHONE, session_id, 0, 2)
    result = _verify(session_id, 0, timing, reveal_received_monotonic_ms=None)
    assert result["detail"] == "capture_timing_required"


def test_one_reveal_allows_exactly_one_verify(enrollment):
    session_id, _, _ = enrollment(liveness=[False, True])
    assert _verify(session_id, 0, {
        "attempt_number": 1, "reveal_received_monotonic_ms": 0.0,
        "monotonic_timestamps": [0.0],
    })["detail"] == "not_revealed"

    timing = reveal_for_verify(main, PHONE, session_id, 0, 2)
    assert _verify(session_id, 0, timing)["ok"] is False
    assert _verify(session_id, 0, timing)["detail"] == "not_revealed"


# ── retry: a new action, at most 2 attempts ─────────────────────────────────

def test_a_retry_reveals_a_different_action(enrollment):
    for _ in range(25):
        session_id, session, _ = enrollment(
            liveness=[False, True], prompts=["blink_turn_left", "smile_nod", "slow_smile"],
        )
        first = _reveal_raw(session_id, 0)
        reveal_mono = 0.0
        _verify(session_id, 0, {
            "attempt_number": 1, "reveal_received_monotonic_ms": reveal_mono,
            "monotonic_timestamps": [reveal_mono],
        })
        retry = _reveal_raw(session_id, 0)

        assert retry["attempt"] == 2
        assert retry["prompt"] != first["prompt"]
        # left/right variants are the same action: never blink_turn_right.
        assert sessions.make_unresolved(retry["prompt"]) != "blink_turn"
        # And not an action another step is already using.
        assert sessions.make_unresolved(retry["prompt"]) not in {"smile_nod", "slow_smile"}
        sessions.SESSIONS.pop(session_id, None)


def test_two_failed_attempts_kill_the_session(enrollment):
    session_id, session, collection = enrollment(liveness=[False, False, True])

    first = _verify(session_id, 0, reveal_for_verify(main, PHONE, session_id, 0, 2))
    assert (first["ok"], first["attempts_remaining"], first["session_dead"]) == (False, 1, False)
    second = _verify(session_id, 0, reveal_for_verify(main, PHONE, session_id, 0, 2))
    assert (second["session_dead"], second["dead_reason"]) == (True, "attempts_exhausted")

    # Nothing more on this session: not this step, not the others.
    assert main._do_reveal(session_id, 0, PHONE)["error"] == "session_dead"
    assert main._do_reveal(session_id, 1, PHONE)["error"] == "session_dead"
    assert "face_encoding" not in collection.document


def test_a_third_reveal_of_a_step_is_refused(enrollment):
    session_id, session, _ = enrollment()
    assert _reveal_raw(session_id, 0)["attempt"] == 1
    assert _reveal_raw(session_id, 0)["attempt"] == 2
    assert main._do_reveal(session_id, 0, PHONE)["error"] == "attempts_exhausted"
    assert session["dead_reason"] == "attempts_exhausted"


def test_a_passed_step_cannot_be_revealed_again(enrollment):
    session_id, _, _ = enrollment()
    assert _verify(session_id, 0, reveal_for_verify(main, PHONE, session_id, 0, 2))["ok"] is True
    assert main._do_reveal(session_id, 0, PHONE)["error"] == "step_already_passed"


def test_every_reveal_and_attempt_is_logged(enrollment, caplog):
    session_id, _, _ = enrollment(liveness=[False, True])
    caplog.set_level(logging.INFO, logger="deepshield.liveness_action")

    _verify(session_id, 0, reveal_for_verify(main, PHONE, session_id, 0, 2))
    _verify(session_id, 0, reveal_for_verify(main, PHONE, session_id, 0, 2))

    messages = [record.getMessage() for record in caplog.records]
    reveals = [m for m in messages if "ACTION_REVEAL" in m]
    attempts = [m for m in messages if "ACTION_ATTEMPT" in m]
    assert len(reveals) == len(attempts) == 2
    assert "index=0 attempt=1/2" in attempts[0] and "result=FAIL" in attempts[0]
    assert "index=0 attempt=2/2" in attempts[1] and "result=PASS" in attempts[1]
    assert "elapsed_ms=" in attempts[0]
    assert PHONE not in " ".join(messages)


# ── Skip ────────────────────────────────────────────────────────────────────

def test_skip_does_not_exist_outside_development(enrollment, monkeypatch):
    session_id, _, _ = enrollment()
    monkeypatch.setattr(main, "APP_ENV", "production")
    response = TestClient(main.app).post(
        "/enroll/skip-prompt",
        headers={"Authorization": f"Bearer {issue_token(PHONE)}"},
        json={"session_id": session_id, "prompt_index": 0},
    )
    assert response.status_code == 404
    assert main.public_config()["action_skip_allowed"] is False


def test_a_skipped_step_counts_as_failed_and_blocks_the_enrollment(enrollment):
    """Development: skip step 0, pass steps 1 and 2. Nothing may be committed,
    not even a development partial enrollment, and the session never passes."""
    session_id, session, collection = enrollment(
        prompts=["blink_smile", "smile_nod", "blink_nod"],
    )
    skipped = main._do_skip_prompt(session_id, 0, PHONE)
    assert skipped == {"ok": False, "detail": "skipped", "commit_blocked": True}
    assert session["prompt_results_by_index"][0]["ok"] is False

    middle = _verify(session_id, 1, reveal_for_verify(main, PHONE, session_id, 1, 2))
    final = _verify(session_id, 2, reveal_for_verify(main, PHONE, session_id, 2, 2))

    assert middle["ok"] is True          # the step itself passed...
    assert final["ok"] is False          # ...but the session cannot.
    assert final["detail"] == "enrollment_session_failed"
    assert not session["profile_committed"]
    assert "face_encoding" not in collection.document
    assert "identity_verification" not in collection.document
