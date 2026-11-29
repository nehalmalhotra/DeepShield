from types import SimpleNamespace

import pytest

import api.twilio_verify as twilio_verify


class _TwilioException(Exception):
    pass


class _RestException(_TwilioException):
    def __init__(self, status, code):
        self.status = status
        self.code = code


class _RequestException(Exception):
    pass


class _FakeResource:
    def __init__(self, client, operation):
        self.client = client
        self.operation = operation

    def create(self, **kwargs):
        self.client.calls.append((self.operation, kwargs))
        error = self.client.errors.get(self.operation)
        if error is not None:
            raise error
        return SimpleNamespace(status=self.client.statuses[self.operation])


class _FakeService:
    def __init__(self, client):
        self.verifications = _FakeResource(client, "send")
        self.verification_checks = _FakeResource(client, "check")


class _FakeV2:
    def __init__(self, client):
        self.client = client
        self.service_sids = []

    def services(self, service_sid):
        self.service_sids.append(service_sid)
        return _FakeService(self.client)


class _FakeClient:
    instances = []
    statuses = {"send": "pending", "check": "approved"}
    errors = {}

    def __init__(self, account_sid, auth_token):
        self.credentials = (account_sid, auth_token)
        self.calls = []
        self.verify = SimpleNamespace(v2=_FakeV2(self))
        self.instances.append(self)


@pytest.fixture
def configured_twilio(monkeypatch):
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "AC" + "a" * 32)
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "test-token")
    monkeypatch.setenv("TWILIO_VERIFY_SERVICE_SID", "VA" + "b" * 32)
    monkeypatch.setattr(
        twilio_verify,
        "_load_sdk",
        lambda: (
            _FakeClient,
            _TwilioException,
            _RestException,
            _RequestException,
        ),
    )
    _FakeClient.instances.clear()
    _FakeClient.statuses = {"send": "pending", "check": "approved"}
    _FakeClient.errors = {}


def test_sms_verification_sends_e164_number(configured_twilio):
    twilio_verify.start_sms_verification("9876543210")

    client = _FakeClient.instances[-1]
    assert client.calls == [
        ("send", {"to": "+919876543210", "channel": "sms"})
    ]
    assert client.verify.v2.service_sids == ["VA" + "b" * 32]


def test_sms_verification_accepts_only_approved_status(configured_twilio):
    assert twilio_verify.check_sms_verification("9876543210", "123456") is True
    assert _FakeClient.instances[-1].calls == [
        ("check", {"to": "+919876543210", "code": "123456"})
    ]

    _FakeClient.statuses["check"] = "pending"
    assert twilio_verify.check_sms_verification("+919876543210", "000000") is False


def test_expired_or_missing_twilio_verification_is_invalid(configured_twilio):
    _FakeClient.errors["check"] = _RestException(status=404, code=20404)

    assert twilio_verify.check_sms_verification("9876543210", "123456") is False


def test_twilio_credentials_are_required(configured_twilio, monkeypatch):
    monkeypatch.delenv("TWILIO_VERIFY_SERVICE_SID")

    with pytest.raises(twilio_verify.TwilioVerifyConfigurationError):
        twilio_verify.start_sms_verification("9876543210")
