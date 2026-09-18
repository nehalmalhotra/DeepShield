import time

import pytest
from fastapi.testclient import TestClient

import api.auth as auth
import api.main as main

PHONE = "9876543210"


@pytest.fixture(autouse=True)
def clear_otp_store():
    auth.otp_store.clear()
    yield
    auth.otp_store.clear()


def test_correct_otp_works_once():
    otp = auth.generate_otp(PHONE)

    assert auth.verify_otp(PHONE, otp) is True
    assert auth.verify_otp(PHONE, otp) is False


def test_expired_otp_fails(monkeypatch):
    now = 1000.0
    monkeypatch.setattr(auth.time, "time", lambda: now)
    otp = auth.generate_otp(PHONE)
    monkeypatch.setattr(auth.time, "time", lambda: now + auth.OTP_TTL_SECONDS)

    assert auth.verify_otp(PHONE, otp) is False


def test_fourth_attempt_fails_even_with_correct_otp():
    otp = auth.generate_otp(PHONE)

    for _ in range(3):
        assert auth.verify_otp(PHONE, "000000") is False
    assert auth.verify_otp(PHONE, otp) is False


def test_send_otp_cooldown_returns_429():
    client = TestClient(main.app)
    first = client.post("/auth/send-otp", json={"phone": PHONE, "name": "Test User"})
    second = client.post("/auth/send-otp", json={"phone": PHONE, "name": "Test User"})

    assert first.status_code == 200
    assert second.status_code == 429
    assert second.json() == {"detail": "otp_cooldown"}


def test_invalid_otp_returns_401():
    client = TestClient(main.app)
    client.post("/auth/send-otp", json={"phone": PHONE, "name": "Test User"})

    response = client.post("/auth/verify-otp", json={"phone": PHONE, "otp": "000000"})

    assert response.status_code == 401
    assert response.json() == {"detail": "invalid_otp"}
