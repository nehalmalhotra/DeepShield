"""DEEPSHIELD_DEMO_ACTIONS limits the rotating expression/movement prompts
to an allowlist. Occlusion is never part of it: with the allowlist set,
enrollment never asks for occlusion, while every third in-call check stays
an occlusion check whether or not the allowlist is set."""

import pytest

import sessions

DEMO = [
    "raise_eyebrows_open_mouth_together",
    "raise_eyebrows_nod",
    "raise_eyebrows_smile_together",
    "open_mouth_smile",
    "nod_smile_together",
]


def _main():
    import api.main as main
    return main


def test_unset_keeps_full_rotation():
    assert sessions._parse_demo_actions(None) is None
    assert sessions._parse_demo_actions(" , ") is None


def test_parse_accepts_unresolved_directional_names():
    assert sessions._parse_demo_actions("raise_eyebrows, blink_smile") == [
        "raise_eyebrows_left", "raise_eyebrows_right", "blink_smile",
    ]


def test_parse_accepts_the_demo_list():
    assert sessions._parse_demo_actions(",".join(DEMO)) == DEMO


def test_parse_rejects_unknown_and_single_action():
    with pytest.raises(RuntimeError, match="unknown"):
        sessions._parse_demo_actions("blink_smile,not_an_action")
    with pytest.raises(RuntimeError, match="at least 2"):
        sessions._parse_demo_actions("raise_eyebrows_left,raise_eyebrows_right")


def test_parse_rejects_occlusion_as_always_on():
    with pytest.raises(
        RuntimeError, match="always on in-call.*not used in enrollment"
    ):
        sessions._parse_demo_actions("blink_smile,open_mouth_smile,occlusion")


def test_unset_enrollment_draws_from_full_rotation_as_before(monkeypatch):
    monkeypatch.setattr(sessions, "DEMO_ACTIONS", None)
    seen = set()
    for _ in range(400):
        session_id, session = sessions.create_session(phone="+10000000000", prompt_count=3)
        assert set(session["prompts"]) <= set(sessions.ENROLLMENT_PROMPTS)
        seen.update(session["prompts"])
        sessions.SESSIONS.pop(session_id, None)
    assert "occlusion" in seen
    assert not seen <= set(DEMO)


def test_enrollment_steps_and_retries_only_from_allowlist(monkeypatch):
    """No occlusion at any enrollment step or retry with the allowlist set."""
    monkeypatch.setattr(sessions, "DEMO_ACTIONS", list(DEMO))
    for _ in range(300):
        session_id, session = sessions.create_session(phone="+10000000000", prompt_count=3)
        assert set(session["prompts"]) <= set(DEMO)
        for index in range(3):
            first = sessions.reveal(session_id, index, now_ms=0)
            assert first["prompt"] in DEMO
            # Abandon the reveal (window passed) -> failed attempt -> retry.
            retry = sessions.reveal(session_id, index, now_ms=10_000_000)
            assert retry["prompt"] in DEMO
            assert retry["prompt"] != first["prompt"]
            again = sessions.reveal(session_id, index, now_ms=20_000_000)
            assert again["prompt"] in DEMO
            assert again["prompt"] != retry["prompt"]
        sessions.SESSIONS.pop(session_id, None)


def test_enrollment_retry_after_occlusion_step_uses_allowlist(monkeypatch):
    monkeypatch.setattr(sessions, "DEMO_ACTIONS", list(DEMO))
    for _ in range(200):
        session_id, session = sessions.create_session(phone="+10000000000", prompt_count=3)
        drawn = sessions._retry_action(session, 0, "occlusion")
        assert drawn in DEMO
        sessions.SESSIONS.pop(session_id, None)


def test_enrollment_never_draws_occlusion_with_allowlist(monkeypatch):
    monkeypatch.setattr(sessions, "DEMO_ACTIONS", list(DEMO))
    for _ in range(2000):
        assert set(sessions._initial_enrollment_prompts(3)) <= set(DEMO)


def test_enrollment_retry_differs_with_only_two_actions(monkeypatch):
    monkeypatch.setattr(sessions, "DEMO_ACTIONS", ["blink_smile", "open_mouth_smile"])
    for _ in range(100):
        session_id, session = sessions.create_session(phone="+10000000000", prompt_count=3)
        assert set(session["prompts"]) <= {"blink_smile", "open_mouth_smile"}
        first = sessions.reveal(session_id, 0, now_ms=0)
        retry = sessions.reveal(session_id, 0, now_ms=10_000_000)
        assert retry["prompt"] in {"blink_smile", "open_mouth_smile"}
        assert retry["prompt"] != first["prompt"]
        sessions.SESSIONS.pop(session_id, None)


def test_unset_enrollment_draw_unchanged(monkeypatch):
    """Unset: the same single draw from the full rotation (occlusion
    included) as before the allowlist existed."""
    monkeypatch.setattr(sessions, "DEMO_ACTIONS", None)
    for seed in range(200):
        sessions.random.seed(seed)
        expected = sessions.random.sample(sessions.ENROLLMENT_PROMPTS, 3)
        sessions.random.seed(seed)
        assert sessions._initial_enrollment_prompts(3) == expected
    sessions.random.seed()
    assert sessions.enrollment_prompt_pool() == sessions.ENROLLMENT_PROMPTS
    assert "occlusion" in sessions.ENROLLMENT_PROMPTS


@pytest.mark.parametrize("allowlist", [None, DEMO], ids=["unset", "set"])
def test_in_call_every_third_check_is_occlusion(monkeypatch, allowlist):
    main = _main()
    monkeypatch.setattr(sessions, "DEMO_ACTIONS", allowlist and list(allowlist))
    if allowlist:
        monkeypatch.setattr(main, "IN_CALL_FACIAL_PROMPTS", list(allowlist))
    facial = set(main.IN_CALL_FACIAL_PROMPTS)
    call_session = {"challenge_opportunities": 0}
    for opportunity in range(1, 61):
        prompt = main._select_live_challenge_prompt(call_session)
        if opportunity % 3 == 0:
            assert prompt in main.OCCLUSION_PROMPTS
        else:
            assert prompt in facial


def test_in_call_liveness_picks_and_retries_stay_in_allowlist(monkeypatch):
    main = _main()
    monkeypatch.setattr(sessions, "DEMO_ACTIONS", list(DEMO))
    monkeypatch.setattr(main, "IN_CALL_FACIAL_PROMPTS", list(DEMO))
    call_session = {"challenge_opportunities": 0}
    for _ in range(90):
        first = main._select_live_challenge_prompt(call_session)
        if first in main.OCCLUSION_PROMPTS:
            continue
        retry = main._select_retry_prompt(
            {"kind": main.CHECK_KIND_LIVENESS, "prompts": [first]}
        )
        assert retry in DEMO and retry != first


def test_occlusion_never_a_rotating_in_call_prompt(monkeypatch):
    """Off the every-third slot, and in any liveness retry, occlusion is
    never drawn, with or without the allowlist."""
    main = _main()
    assert not set(main.IN_CALL_FACIAL_PROMPTS) & {"occlusion", *main.OCCLUSION_PROMPTS}
    for demo in (None, list(DEMO)):
        monkeypatch.setattr(sessions, "DEMO_ACTIONS", demo)
        if demo:
            monkeypatch.setattr(main, "IN_CALL_FACIAL_PROMPTS", demo)
        call_session = {"challenge_opportunities": 0}
        for opportunity in range(1, 301):
            prompt = main._select_live_challenge_prompt(call_session)
            if opportunity % 3:
                assert prompt not in main.OCCLUSION_PROMPTS
                retry = main._select_retry_prompt(
                    {"kind": main.CHECK_KIND_LIVENESS, "prompts": [prompt]}
                )
                assert retry not in main.OCCLUSION_PROMPTS
