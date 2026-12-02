"""Unit tests for JWT issuance/validation (auth_jwt.py) and the /enroll,
/call endpoint protection wired through api/main.require_auth."""
import time

import jwt
import pytest

import auth_jwt
from auth_jwt import TokenError, decode_token, issue_token


def test_issue_and_decode_roundtrip():
    token = issue_token("+919876543210")
    payload = decode_token(token)
    assert payload["phone"] == "+919876543210"
    assert "exp" in payload


def test_decode_missing_token_raises():
    with pytest.raises(TokenError) as exc_info:
        decode_token(None)
    assert exc_info.value.reason == "missing_token"


def test_decode_garbage_token_raises_invalid():
    with pytest.raises(TokenError) as exc_info:
        decode_token("not-a-real-jwt")
    assert exc_info.value.reason == "invalid_token"


def test_decode_expired_token_raises():
    token = issue_token("+919876543210", expire_minutes=-1)
    with pytest.raises(TokenError) as exc_info:
        decode_token(token)
    assert exc_info.value.reason == "token_expired"


def test_decode_wrong_secret_raises_invalid():
    bad_token = jwt.encode(
        {"phone": "+919876543210", "exp": int(time.time()) + 60},
        "wrong-secret",
        algorithm=auth_jwt.JWT_ALGORITHM,
    )
    with pytest.raises(TokenError) as exc_info:
        decode_token(bad_token)
    assert exc_info.value.reason == "invalid_token"


# ── Endpoint-level enforcement ─────────────────────────────────────────────

@pytest.fixture()
def client():
    from fastapi.testclient import TestClient
    import api.main as m
    return TestClient(m.app)


def test_enroll_challenge_requires_token(client):
    r = client.get("/enroll/challenge")
    assert r.status_code == 401
    assert r.json()["detail"] == "missing_token"


def test_enroll_challenge_rejects_garbage_token(client):
    r = client.get("/enroll/challenge", headers={"Authorization": "Bearer garbage"})
    assert r.status_code == 401
    assert r.json()["detail"] == "invalid_token"


def test_enroll_challenge_accepts_valid_token(client, monkeypatch):
    import api.main as m
    import database.mongo as mongo

    token = issue_token("+919998887776")
    users = mongo._InMemoryCollection()
    users.insert_one({"phone": "+919998887776", "member_id": "member-test"})
    monkeypatch.setattr(m, "users_collection", users)
    r = client.get("/enroll/challenge", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200
    assert "session_id" in r.json()


def test_call_join_verify_requires_token(client):
    r = client.post("/call/join-verify", json={"frames": []})
    assert r.status_code == 401


