import os
import sys
from types import SimpleNamespace

try:
    from pymongo import MongoClient
except ImportError:
    MongoClient = None


class _InMemoryCollection:
    def __init__(self):
        self._documents = []

    def find_one(self, query=None):
        query = query or {}

        for document in self._documents:
            if all(document.get(key) == value for key, value in query.items()):
                return document

        return None

    def insert_one(self, document):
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


if MongoClient is None:
    print("WARNING: user store backend=in-memory; pymongo is not installed",
          file=sys.stderr)
    users_collection = _InMemoryCollection()
    print("WARNING: user store backend=in-memory (data will NOT persist)")
else:
    try:
        mongo_uri = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
        client = MongoClient(mongo_uri,
                             serverSelectionTimeoutMS=2000)
        client.admin.command("ping")
        db = client["deepshield"]
        users_collection = db["users"]
        print("WARNING: user store backend=mongo")
    except Exception:
        print("WARNING: user store backend=in-memory; MongoDB is unreachable",
              file=sys.stderr)
        users_collection = _InMemoryCollection()
        print("WARNING: user store backend=in-memory (data will NOT persist)")
