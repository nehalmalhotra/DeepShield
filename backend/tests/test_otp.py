import time

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import api.auth as auth
import api.main as main
from api.twilio_verify import TwilioVerifyConfigurationError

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
    monkeypatch.setattr(
        main,
        "start_sms_verification",
        lambda _phone: pytest.fail("development must not call Twilio"),
    )

    response = main._do_send_otp("9000000102", "Test User")
    captured = capsys.readouterr()

    assert response["dev_otp"].isdigit()
    assert len(response["dev_otp"]) == 6
    assert f"[DEV ONLY] OTP: {response['dev_otp']}" in captured.out


def test_production_otp_uses_twilio_without_returning_code(monkeypatch, capsys):
    monkeypatch.setattr(main, "APP_ENV", "production")
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setattr(main.liveness_thresholds, "LIVENESS_TEST_MODE", False)
    sent_to = []
    monkeypatch.setattr(main, "start_sms_verification", sent_to.append)

    response = main._do_send_otp("9000000103", "Test User")
    captured = capsys.readouterr()

    assert response == {"ok": True, "delivery_channel": "sms"}
    assert sent_to == ["9000000103"]
    assert auth.get_otp_provider("9000000103") == "twilio"
    assert auth.get_otp_record("9000000103")["otp"] is None
    assert "dev_otp" not in response
    assert "[DEV ONLY] OTP:" not in captured.out


def test_production_otp_fails_explicitly_when_twilio_is_unconfigured(monkeypatch):
    monkeypatch.setattr(main, "APP_ENV", "production")
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setattr(main.liveness_thresholds, "LIVENESS_TEST_MODE", False)

    def fail_send(_phone):
        raise TwilioVerifyConfigurationError("missing Twilio settings")

    monkeypatch.setattr(main, "start_sms_verification", fail_send)

    with pytest.raises(HTTPException) as exc_info:
        main._do_send_otp("9000000104", "Test User")

    assert exc_info.value.status_code == 503
    assert exc_info.value.detail == "otp_provider_not_configured"
    assert "9000000104" not in auth.otp_store


def test_twilio_otp_verification_uses_provider_and_creates_account(monkeypatch):
    auth.store_twilio_verification(PHONE, "Test User")
    checked = []
    monkeypatch.setattr(
        main,
        "check_sms_verification",
        lambda phone, code: checked.append((phone, code)) or code == "123456",
    )
    monkeypatch.setattr(main, "_upsert_user", lambda _phone, name: name)
    monkeypatch.setattr(main, "issue_token", lambda _phone, _name: "test-token")

    response = main._do_verify_otp(PHONE, "123456")

    assert checked == [(PHONE, "123456")]
    assert response == {"ok": True, "token": "test-token"}
    assert PHONE not in auth.otp_store


def test_invalid_twilio_otp_counts_attempt_and_is_rejected(monkeypatch):
    auth.store_twilio_verification(PHONE, "Test User")
    monkeypatch.setattr(main, "check_sms_verification", lambda _phone, _code: False)

    with pytest.raises(HTTPException) as exc_info:
        main._do_verify_otp(PHONE, "000000")

    assert exc_info.value.status_code == 401
    assert exc_info.value.detail == "invalid_otp"
    assert auth.get_otp_record(PHONE)["attempts"] == 1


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
