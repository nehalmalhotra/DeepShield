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
