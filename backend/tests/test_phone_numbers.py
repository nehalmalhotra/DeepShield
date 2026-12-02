"""One account per phone number, however it is typed (E.164 everywhere)."""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import api.auth as auth
import api.main as main
from auth_jwt import issue_token
from phone_numbers import normalize_phone

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from migrate_phone_e164 import plan  # noqa: E402  (no database access at import)

FORMS = ["9876543210", "+919876543210", "+91 98765 43210", "09876543210"]


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    auth.otp_store.clear()
    store = main.users_collection                  # the in-memory test store
    before = list(store._documents)
    yield
    auth.otp_store.clear()
    store._documents[:] = before


@pytest.mark.parametrize("typed", FORMS + ["919876543210", " 98765-43210 ", "(+91) 98765 43210"])
def test_every_form_normalises_to_e164(typed):
    assert normalize_phone(typed) == "+919876543210"


@pytest.mark.parametrize("bad", ["", "12345", "98765432100", "+19876543210", "+91987654321",
                                 "98765abcde", "0098765432", None, 9876543210])
def test_other_input_is_rejected(bad):
    with pytest.raises(ValueError):
        normalize_phone(bad)


def test_the_four_forms_log_in_to_the_same_user():
    client = TestClient(main.app)
    member_ids, phones = set(), set()
    for typed in FORMS:
        auth.otp_store.clear()                      # no cooldown between forms
        sent = client.post("/auth/send-otp", json={"phone": typed, "name": "Asha"})
        assert sent.status_code == 200, sent.json()
        verified = client.post("/auth/verify-otp",
                               json={"phone": typed, "otp": sent.json()["dev_otp"]})
        assert verified.status_code == 200, verified.json()
        user = main.users_collection.find_one({"phone": "+919876543210"})
        member_ids.add(user["member_id"])
        phones.add(main.decode_token(verified.json()["token"])["phone"])
    assert len(member_ids) == 1
    assert phones == {"+919876543210"}
    for raw in ("9876543210", "09876543210"):
        assert main.users_collection.find_one({"phone": raw}) is None


def test_a_token_issued_before_normalisation_still_finds_the_user():
    main.users_collection.insert_one({"phone": "+919876543210", "name": "Asha",
                                      "member_id": "m-asha"})
    response = TestClient(main.app).get(
        "/profile", headers={"Authorization": f"Bearer {issue_token('9876543210')}"},
    )
    assert response.status_code == 200, response.json()


def test_an_invalid_phone_is_a_422():
    response = TestClient(main.app).post("/auth/send-otp", json={"phone": "12345", "name": "x"})
    assert response.status_code == 422


def test_the_migration_plan_normalises_and_reports_collisions():
    users = [
        {"_id": 1, "phone": "9000000001", "member_id": "a"},
        {"_id": 2, "phone": "+919000000002", "member_id": "b"},          # already canonical
        {"_id": 3, "phone": "9000000003", "member_id": "c"},
        {"_id": 4, "phone": "+919000000003", "member_id": "d"},          # same number as 3
        {"_id": 5, "phone": "garbage", "member_id": "e"},
    ]
    changes, collisions, invalid = plan(users)
    assert [(doc["_id"], new) for doc, new in changes] == [(1, "+919000000001")]
    assert {k: [d["_id"] for d in v] for k, v in collisions.items()} == {"+919000000003": [3, 4]}
    assert [doc["_id"] for doc in invalid] == [5]
