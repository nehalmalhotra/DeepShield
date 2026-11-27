import os


# Keep backend tests isolated from any developer-provided Atlas URI.
os.environ["APP_ENV"] = "development"
os.environ["MONGO_URI"] = "disabled-for-tests"
os.environ["MONGO_ALLOW_IN_MEMORY_FALLBACK"] = "true"


import pytest  # noqa: E402


@pytest.fixture
def regular_challenges(monkeypatch):
    """Yellow raises a REGULAR facial-action challenge (occlusion prompts
    off), for tests written against the regular challenge path. Occlusion
    is on by default; tests/test_occlusion_challenges.py covers it."""
    import api.main as main
    monkeypatch.setattr(main, "OCCLUSION_CHALLENGES_ENABLED", False)


@pytest.fixture(autouse=True)
def reset_join_state():
    """Join attempt counts and pending join checks are per-process memory:
    start every test with none, so the attempt limit never leaks between
    tests that join as the same phone."""
    import api.main as main
    main.JOIN_ATTEMPTS.clear()
    main.JOIN_CHECKS.clear()
    yield
    main.JOIN_ATTEMPTS.clear()
    main.JOIN_CHECKS.clear()


@pytest.fixture
def join_without_occlusion(monkeypatch):
    """/call/join-verify issues the call token right after the face match,
    as with OCCLUSION_CHALLENGES=0, for tests about what comes after the
    join rather than the join's occlusion step (tests/test_join_occlusion.py)."""
    import api.main as main
    monkeypatch.setattr(main, "OCCLUSION_CHALLENGES_ENABLED", False)
