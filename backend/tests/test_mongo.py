import logging

import pytest

import database.mongo as mongo
import api.main as main


class _FakeAdmin:
    def __init__(self, ping_error=None):
        self.ping_error = ping_error
        self.commands = []

    def command(self, name):
        self.commands.append(name)
        if self.ping_error:
            raise self.ping_error
        return {"ok": 1}


class _FakeDatabase:
    def __init__(self, collection):
        self.collection = collection

    def __getitem__(self, name):
        assert name == "users"
        return self.collection


class _FakeMongoClient:
    def __init__(self, collection, ping_error=None):
        self.admin = _FakeAdmin(ping_error)
        self.database = _FakeDatabase(collection)
        self.close_called = False

    def __getitem__(self, name):
        assert name == "deepshield"
        return self.database

    def close(self):
        self.close_called = True


def _configure(monkeypatch, app_env="development", allow_fallback="false"):
    monkeypatch.setenv("APP_ENV", app_env)
    monkeypatch.setenv("MONGO_URI", "mock-uri-for-tests")
    monkeypatch.setenv("MONGO_ALLOW_IN_MEMORY_FALLBACK", allow_fallback)


def test_successful_connection_pings_and_selects_existing_collection(monkeypatch, caplog):
    _configure(monkeypatch)
    collection = object()
    fake_client = _FakeMongoClient(collection)
    calls = []

    def mongo_client(uri, **kwargs):
        calls.append((uri, kwargs))
        return fake_client

    monkeypatch.setattr(mongo, "MongoClient", mongo_client)
    with caplog.at_level(logging.INFO, logger="database.mongo"):
        result = mongo.initialize_user_store()

    assert result is collection
    assert mongo.client is fake_client
    assert fake_client.admin.commands == ["ping"]
    assert calls == [(
        "mock-uri-for-tests",
        {"serverSelectionTimeoutMS": 2000},
    )]
    assert "MongoDB connected successfully" in caplog.text
    assert "mongodb://" not in caplog.text


def test_production_connection_failure_aborts_even_if_fallback_flag_is_set(
    monkeypatch, caplog
):
    _configure(monkeypatch, app_env="production", allow_fallback="true")
    uri = "mock-uri-for-tests"
    fake_client = _FakeMongoClient(
        object(), ping_error=RuntimeError(f"connection failed for {uri}")
    )
    monkeypatch.setattr(mongo, "MongoClient", lambda *_args, **_kwargs: fake_client)

    with caplog.at_level(logging.ERROR, logger="database.mongo"):
        with pytest.raises(RuntimeError, match="startup aborted") as error:
            mongo.initialize_user_store()

    assert fake_client.close_called
    assert uri not in str(error.value)
    assert uri not in caplog.text
    assert mongo.client is None


def test_development_fallback_requires_explicit_opt_in(monkeypatch):
    _configure(monkeypatch, allow_fallback="false")
    fake_client = _FakeMongoClient(
        object(), ping_error=RuntimeError("connection failed")
    )
    monkeypatch.setattr(mongo, "MongoClient", lambda *_args, **_kwargs: fake_client)

    with pytest.raises(RuntimeError, match="startup aborted"):
        mongo.initialize_user_store()


def test_development_fallback_is_non_persistent_and_logged(monkeypatch, caplog):
    _configure(monkeypatch, allow_fallback="true")
    fake_client = _FakeMongoClient(
        object(), ping_error=RuntimeError("connection failed")
    )
    monkeypatch.setattr(mongo, "MongoClient", lambda *_args, **_kwargs: fake_client)

    with caplog.at_level(logging.WARNING, logger="database.mongo"):
        result = mongo.initialize_user_store()

    assert isinstance(result, mongo._InMemoryCollection)
    assert "Data will NOT persist" in caplog.text
    assert fake_client.close_called


def test_provisional_evidence_store_creates_expiry_index(monkeypatch):
    class EvidenceCollection:
        def __init__(self):
            self.indexes = []

        def create_index(self, keys, **options):
            self.indexes.append((keys, options))

    evidence_collection = EvidenceCollection()

    class Database:
        def __getitem__(self, name):
            assert name == "provisional_verification_evidence"
            return evidence_collection

    class Client:
        def __getitem__(self, name):
            assert name == "deepshield"
            return Database()

    monkeypatch.setattr(mongo, "client", Client())

    assert mongo.initialize_provisional_evidence_store() is evidence_collection
    assert evidence_collection.indexes[0] == (
        "expires_at",
        {"expireAfterSeconds": 0, "name": "provisional_evidence_ttl"},
    )


def test_user_creation_and_retrieval_continue_working(monkeypatch):
    collection = mongo._InMemoryCollection()
    monkeypatch.setattr(main, "users_collection", collection)

    stored_name = main._upsert_user("+919000000101", "Ada Lovelace")
    user = collection.find_one({"phone": "+919000000101"})

    assert stored_name == "Ada Lovelace"
    assert user["name"] == "Ada Lovelace"
    assert user["phone"] == "+919000000101"
    assert user["member_id"]


def test_existing_user_updates_preserve_ids_and_face_enrollment(monkeypatch):
    collection = mongo._InMemoryCollection()
    phone = "+919000000102"
    face_encoding = [0.25] * 128
    baseline = {"reaction": 0.4}
    liveness_sessions = [{"ok": True}]
    collection.insert_one({
        "phone": phone,
        "name": None,
        "member_id": "stable-member-id",
        "face_encoding": face_encoding,
        "baseline": baseline,
        "liveness_sessions": liveness_sessions,
    })
    monkeypatch.setattr(main, "users_collection", collection)

    main._upsert_user(phone, "Grace Hopper")
    user = collection.find_one({"phone": phone})

    assert user == {
        "phone": phone,
        "name": "Grace Hopper",
        "member_id": "stable-member-id",
        "face_encoding": face_encoding,
        "baseline": baseline,
        "liveness_sessions": liveness_sessions,
    }
