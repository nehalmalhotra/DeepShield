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

        push_updates = update.get("$push", {})

        for field, value in push_updates.items():
            document.setdefault(field, []).append(value)

        return SimpleNamespace(matched_count=1, modified_count=1)


if MongoClient is None:
    print("WARNING: pymongo not installed — using in-memory store (data will NOT persist)",
          file=sys.stderr)
    users_collection = _InMemoryCollection()
    print("STARTUP: user store = in-memory (pymongo not installed)")
else:
    try:
        client = MongoClient("mongodb://localhost:27017/",
                             serverSelectionTimeoutMS=2000)
        client.admin.command("ping")
        db = client["deepshield"]
        users_collection = db["users"]
        print("STARTUP: user store = MongoDB (mongodb://localhost:27017/deepshield)")
    except Exception:
        print("WARNING: MongoDB unreachable — using in-memory store (data will NOT persist)",
              file=sys.stderr)
        users_collection = _InMemoryCollection()
        print("STARTUP: user store = in-memory (MongoDB unreachable)")
