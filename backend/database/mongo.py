import logging
import os
from types import SimpleNamespace

from config import APP_ENV

try:
    from pymongo import MongoClient
    from pymongo.errors import DuplicateKeyError, PyMongoError
except ImportError:
    MongoClient = None

    class PyMongoError(Exception):
        pass

    class DuplicateKeyError(PyMongoError):
        pass


logger = logging.getLogger(__name__)


class _InMemoryCollection:
    def __init__(self):
        self._documents = []

    @staticmethod
    def _matches(document, query):
        for key, value in query.items():
            if isinstance(value, dict):
                if "$exists" in value and (key in document) != bool(value["$exists"]):
                    return False
                if "$lte" in value and (
                    key not in document or document[key] > value["$lte"]
                ):
                    return False
                if "$gt" in value and (
                    key not in document or document[key] <= value["$gt"]
                ):
                    return False
            elif document.get(key) != value:
                return False
        return True

    def find_one(self, query=None):
        query = query or {}

        for document in self._documents:
            if self._matches(document, query):
                return document

        return None

    def find(self, query=None):
        query = query or {}
        return [
            document for document in self._documents
            if self._matches(document, query)
        ]

    def insert_one(self, document):
        if "_id" in document and self.find_one({"_id": document["_id"]}):
            raise DuplicateKeyError("duplicate _id")
        self._documents.append(dict(document))
        return SimpleNamespace(inserted_id=len(self._documents))

    def update_one(self, query, update):
        document = self.find_one(query)

        if document is None:
            return SimpleNamespace(matched_count=0, modified_count=0)

        for field, value in update.get("$set", {}).items():
            document[field] = value

        for field, value in update.get("$push", {}).items():
            document.setdefault(field, []).append(value)

        return SimpleNamespace(matched_count=1, modified_count=1)

    def update_many(self, query, update):
        matched_count = 0
        for document in self._documents:
            if self._matches(document, query):
                document.update(update.get("$set", {}))
                matched_count += 1
        return SimpleNamespace(matched_count=matched_count, modified_count=matched_count)

    def delete_many(self, query):
        retained = [
            document for document in self._documents
            if not self._matches(document, query)
        ]
        deleted_count = len(self._documents) - len(retained)
        self._documents = retained
        return SimpleNamespace(deleted_count=deleted_count)

    def create_index(self, *_args, **_kwargs):
        return "in_memory_index"


client = None


def _unavailable_store(reason):
    runtime_env = os.getenv("APP_ENV", "production").strip().lower()
    allow_fallback = os.getenv(
        "MONGO_ALLOW_IN_MEMORY_FALLBACK", ""
    ).strip().lower() in {"1", "true", "yes", "on"}

    if APP_ENV == "development" and runtime_env == "development" and allow_fallback:
        logger.warning(
            "MongoDB unavailable (%s); using in-memory user storage. "
            "Data will NOT persist.",
            reason,
        )
        return _InMemoryCollection()

    logger.error(
        "MongoDB unavailable (%s); startup aborted. Check PyMongo, MONGO_URI, "
        "and MongoDB network/access configuration.",
        reason,
    )
    raise RuntimeError(
        f"MongoDB unavailable ({reason}); startup aborted. Check PyMongo, "
        "MONGO_URI, and MongoDB network/access configuration."
    ) from None


def initialize_user_store():
    global client
    client = None

    mongo_uri = os.getenv("MONGO_URI")
    if not mongo_uri:
        return _unavailable_store("MONGO_URI is not configured")

    if MongoClient is None:
        return _unavailable_store("PyMongo is not installed")

    candidate = None
    try:
        candidate = MongoClient(mongo_uri, serverSelectionTimeoutMS=2000)
        candidate.admin.command("ping")
        collection = candidate["deepshield"]["users"]
    except Exception:
        if candidate is not None:
            try:
                candidate.close()
            except Exception:
                logger.warning("Could not close the unsuccessful MongoDB client.")
        return _unavailable_store("connection check failed")

    client = candidate
    logger.info(
        "MongoDB connected successfully; using database=deepshield "
        "collection=users."
    )
    return collection


users_collection = initialize_user_store()


def initialize_provisional_evidence_store():
    if client is None:
        return _InMemoryCollection()

    collection = client["deepshield"]["provisional_verification_evidence"]
    try:
        collection.create_index(
            "expires_at",
            expireAfterSeconds=0,
            name="provisional_evidence_ttl",
        )
        collection.create_index(
            [("participant_id", 1), ("server_timestamp", -1)],
            name="provisional_evidence_participant_time",
        )
    except PyMongoError as exc:
        logger.error(
            "Could not initialize provisional evidence indexes (%s).",
            type(exc).__name__,
        )
        raise RuntimeError(
            "Could not initialize provisional evidence expiry indexes."
        ) from exc
    return collection


provisional_evidence_collection = initialize_provisional_evidence_store()
