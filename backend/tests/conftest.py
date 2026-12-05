import os


# Keep backend tests isolated from any developer-provided Atlas URI.
os.environ["APP_ENV"] = "development"
os.environ["MONGO_URI"] = "disabled-for-tests"
os.environ["MONGO_ALLOW_IN_MEMORY_FALLBACK"] = "true"
# Never append test rows to the real verification CSV under backend/logs/.
os.environ["DEEPSHIELD_VERIFICATION_CSV"] = "false"
# Tests stub dlib in this process; a separate encoder process would not see
# the stubs (see ml_signals.compute_encoding_at).
os.environ["DEEPSHIELD_DLIB_SUBPROCESS"] = "false"
# A developer's backend/.env may enable GenConViT (load_dotenv in api/main.py
# never overrides a set variable); tests that need the worker pass settings.
os.environ["DEEPSHIELD_GENCONVIT_ENABLED"] = "false"
# Same for a demo action allowlist: tests run with the full rotation and set
# sessions.DEMO_ACTIONS themselves where they need it.
os.environ["DEEPSHIELD_DEMO_ACTIONS"] = ""


# The team's MongoDB (Atlas) is shared: no test may ever connect to it. Any
# real client construction fails loudly; tests that exercise the connection
# code (test_mongo.py) patch database.mongo.MongoClient with a fake.
import pymongo  # noqa: E402


class _NoRealMongoClient:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("tests must never connect to a real MongoDB")


pymongo.MongoClient = _NoRealMongoClient

import pytest  # noqa: E402


@pytest.fixture(autouse=True, scope="session")
def _never_the_real_database():
    import database.mongo as mongo

    assert os.environ["MONGO_URI"] == "disabled-for-tests"
    assert mongo.MongoClient is _NoRealMongoClient or mongo.MongoClient is None
    assert mongo.client is None, "a test connected to MongoDB"
    yield
    assert mongo.client is None or not isinstance(mongo.client, pymongo.mongo_client.MongoClient),         "a test connected to MongoDB"


@pytest.fixture(autouse=True)
def _primary_face_follows_face_count_stubs(monkeypatch):
    """Enrollment detects faces with cv_engine.extract_primary_face. Many
    tests stub the older extract_landmarks_with_face_count instead; while
    one is stubbed, extract_primary_face answers from that stub, and a
    stubbed second face counts as a full-size one (area ratio 1.0)."""
    import cv_engine

    original_count = cv_engine.extract_landmarks_with_face_count
    real_primary = cv_engine.extract_primary_face

    def primary(frame):
        current = cv_engine.extract_landmarks_with_face_count
        if current is original_count:
            return real_primary(frame)
        landmarks, count = current(frame)
        return landmarks, count, (1.0 if count >= 2 else None)

    monkeypatch.setattr(cv_engine, "extract_primary_face", primary)
