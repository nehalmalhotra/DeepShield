"""One-off: rewrite users.phone to its canonical E.164 form (+91XXXXXXXXXX).

Dry run by default: lists every change (document id, member_id, old -> new
format; numbers are masked) and every collision, i.e. two or more users whose
numbers normalise to the same E.164 number. Collisions are never touched
unless named with --keep MEMBER_ID: that group's other users are backed up
and deleted (with their provisional_verification_evidence) and the kept one
is normalised.

--apply first writes a full backup of the users collection to --backup-dir
and then updates each user with a compare-and-swap on its old phone, so a
concurrent change is never overwritten.

Usage (needs the same MONGO_URI as the API; never run from tests):
    cd backend
    python scripts/migrate_phone_e164.py                      # report only
    python scripts/migrate_phone_e164.py --apply --keep fcee16a19b7d
"""
import argparse
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from phone_numbers import normalize_phone_or_none  # noqa: E402


def _masked(phone):
    return "******" + str(phone)[-4:]


def _format(phone):
    phone = str(phone)
    if phone.startswith("+"):
        return "e164"
    return f"{len(phone)}-digit"


def plan(users):
    """(changes, collisions, invalid) for a list of user documents.

    changes: [(doc, new_phone)] for non-colliding users whose stored phone
    is not canonical; collisions: {canonical: [docs]} with 2+ users;
    invalid: [doc] whose phone cannot be normalised."""
    groups, invalid = defaultdict(list), []
    for doc in users:
        canonical = normalize_phone_or_none(doc.get("phone"))
        if canonical is None:
            invalid.append(doc)
        else:
            groups[canonical].append(doc)
    changes, collisions = [], {}
    for canonical, docs in groups.items():
        if len(docs) > 1:
            collisions[canonical] = docs
        elif docs[0].get("phone") != canonical:
            changes.append((docs[0], canonical))
    return changes, collisions, invalid


def _describe(doc):
    return (f"_id={doc['_id']} member_id={doc.get('member_id')} "
            f"name={str(doc.get('name'))[:24]!r} phone={_masked(doc.get('phone'))} "
            f"format={_format(doc.get('phone'))} "
            f"identity={(doc.get('identity_verification') or {}).get('status')}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--keep", action="append", default=[],
                        help="member_id to keep in its collision group (others deleted)")
    parser.add_argument("--backup-dir", default=str(BACKEND.parents[1] / "backups"))
    args = parser.parse_args(argv)

    from dotenv import load_dotenv
    from bson import json_util
    from pymongo import MongoClient

    load_dotenv(BACKEND / ".env")
    uri = os.getenv("MONGO_URI")
    if not uri or not uri.startswith("mongodb"):
        sys.exit("MONGO_URI is not a MongoDB URI; refusing to run")
    db = MongoClient(uri, serverSelectionTimeoutMS=8000)["deepshield"]
    users = list(db.users.find({}))
    changes, collisions, invalid = plan(users)

    print(f"users: {len(users)}  to normalise: {len(changes)}  "
          f"collisions: {len(collisions)}  invalid: {len(invalid)}")
    for doc, new in changes:
        print(f"  CHANGE {_describe(doc)} -> e164 {_masked(new)}")
    resolutions = {}
    for canonical, docs in collisions.items():
        keep = [d for d in docs if d.get("member_id") in args.keep]
        print(f"  COLLISION {_masked(canonical)}: {len(docs)} users"
              + (f" (keeping {keep[0].get('member_id')})" if len(keep) == 1 else " (untouched)"))
        for doc in docs:
            print(f"    {_describe(doc)}")
        if len(keep) == 1:
            resolutions[canonical] = (keep[0], [d for d in docs if d is not keep[0]])
    for doc in invalid:
        print(f"  INVALID (untouched) {_describe(doc)}")

    if not args.apply:
        print("dry run: nothing written (--apply to write)")
        return

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_dir = Path(args.backup_dir)
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup = backup_dir / f"users_{stamp}_before_e164_apply.json"
    backup.write_text(json_util.dumps(users, indent=1,
                                      json_options=json_util.CANONICAL_JSON_OPTIONS),
                      encoding="utf-8")
    print(f"backup: {backup}")

    for canonical, (kept, removed) in resolutions.items():
        evidence = list(db.provisional_verification_evidence.find(
            {"participant_id": {"$in": [d.get("member_id") for d in removed]}}
        ))
        removed_file = backup_dir / f"deleted_collision_{stamp}_{removed[0].get('member_id')}.json"
        removed_file.write_text(json_util.dumps(
            {"users": removed, "provisional_verification_evidence": evidence}, indent=1,
            json_options=json_util.CANONICAL_JSON_OPTIONS,
        ), encoding="utf-8")
        print(f"deleted-users backup: {removed_file}")
        for doc in removed:
            deleted = db.users.delete_one({"_id": doc["_id"], "phone": doc["phone"]}).deleted_count
            gone = db.provisional_verification_evidence.delete_many(
                {"participant_id": doc.get("member_id")}
            ).deleted_count
            print(f"  DELETED users={deleted} evidence={gone} {_describe(doc)}")
        changes.append((kept, canonical))

    for doc, new in changes:
        if doc.get("phone") == new:
            continue
        result = db.users.update_one({"_id": doc["_id"], "phone": doc["phone"]},
                                     {"$set": {"phone": new}})
        print(f"  {'UPDATED' if result.modified_count else 'SKIPPED (changed meanwhile)'} "
              f"_id={doc['_id']} member_id={doc.get('member_id')} "
              f"{_format(doc['phone'])} -> e164 {_masked(new)}")


if __name__ == "__main__":
    main()
