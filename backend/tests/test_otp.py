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


def test_generated_otp_is_not_written_to_console(capsys):
    otp = auth.generate_otp(PHONE)

    captured = capsys.readouterr()

    assert otp.isdigit() and len(otp) == 6
    assert otp not in captured.out
    assert otp not in captured.err


def test_dev_otp_is_returned_only_when_development_is_explicit(monkeypatch, capsys):
    monkeypatch.setattr(main, "APP_ENV", "development")
    monkeypatch.delenv("APP_ENV", raising=False)

    response = main._do_send_otp("9000000101", "Test User")
    captured = capsys.readouterr()

    assert "dev_otp" not in response
    assert "[DEV ONLY] OTP:" not in captured.out


def test_dev_otp_is_printed_and_returned_in_explicit_development(monkeypatch, capsys):
    monkeypatch.setattr(main, "APP_ENV", "development")
    monkeypatch.setenv("APP_ENV", "development")

    response = main._do_send_otp("9000000102", "Test User")
    captured = capsys.readouterr()

    assert response["dev_otp"].isdigit()
    assert len(response["dev_otp"]) == 6
    assert f"[DEV ONLY] OTP: {response['dev_otp']}" in captured.out


def test_otp_is_not_printed_or_returned_outside_development(monkeypatch, capsys):
    monkeypatch.setattr(main, "APP_ENV", "production")
    monkeypatch.setenv("APP_ENV", "production")

    response = main._do_send_otp("9000000103", "Test User")
    captured = capsys.readouterr()

    assert "dev_otp" not in response
    assert "[DEV ONLY] OTP:" not in captured.out


def test_debug_metrics_override_is_ignored_outside_development(monkeypatch):
    monkeypatch.setattr(main, "APP_ENV", "production")
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("DEBUG_METRICS", "1")

    assert main._debug_metrics_enabled() is False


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
