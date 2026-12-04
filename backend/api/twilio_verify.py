import os
import re


class TwilioVerifyConfigurationError(RuntimeError):
    pass


class TwilioVerifyProviderError(RuntimeError):
    def __init__(self, status=None, code=None):
        super().__init__("Twilio Verify request failed")
        self.status = status
        self.code = code


def _load_sdk():
    try:
        from requests.exceptions import RequestException
        from twilio.base.exceptions import TwilioException, TwilioRestException
        from twilio.rest import Client
    except ImportError as exc:
        raise TwilioVerifyConfigurationError(
            "The Twilio SDK is not installed"
        ) from exc
    return Client, TwilioException, TwilioRestException, RequestException


def _client(client_class):
    account_sid = os.getenv("TWILIO_ACCOUNT_SID", "").strip()
    auth_token = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
    service_sid = os.getenv("TWILIO_VERIFY_SERVICE_SID", "").strip()
    missing = [
        name for name, value in (
            ("TWILIO_ACCOUNT_SID", account_sid),
            ("TWILIO_AUTH_TOKEN", auth_token),
            ("TWILIO_VERIFY_SERVICE_SID", service_sid),
        )
        if not value
    ]
    if missing:
        raise TwilioVerifyConfigurationError(
            f"Missing Twilio settings: {', '.join(missing)}"
        )
    if not re.fullmatch(r"AC[0-9a-fA-F]{32}", account_sid):
        raise TwilioVerifyConfigurationError("TWILIO_ACCOUNT_SID is invalid")
    if not re.fullmatch(r"VA[0-9a-fA-F]{32}", service_sid):
        raise TwilioVerifyConfigurationError("TWILIO_VERIFY_SERVICE_SID is invalid")
    return client_class(account_sid, auth_token), service_sid


def _to_e164(phone):
    if re.fullmatch(r"\d{10}", phone):
        return f"+91{phone}"
    if re.fullmatch(r"\+91\d{10}", phone):
        return phone
    raise ValueError("phone must be a 10-digit Indian number")


def start_sms_verification(phone):
    client_class, twilio_exception, rest_exception, request_exception = _load_sdk()
    client, service_sid = _client(client_class)
    try:
        verification = client.verify.v2.services(service_sid).verifications.create(
            to=_to_e164(phone),
            channel="sms",
        )
    except rest_exception as exc:
        raise TwilioVerifyProviderError(
            status=getattr(exc, "status", None),
            code=getattr(exc, "code", None),
        ) from exc
    except (twilio_exception, request_exception) as exc:
        raise TwilioVerifyProviderError() from exc

    if getattr(verification, "status", None) != "pending":
        raise TwilioVerifyProviderError()


def check_sms_verification(phone, code):
    client_class, twilio_exception, rest_exception, request_exception = _load_sdk()
    client, service_sid = _client(client_class)
    try:
        result = client.verify.v2.services(service_sid).verification_checks.create(
            to=_to_e164(phone),
            code=code,
        )
    except rest_exception as exc:
        if getattr(exc, "status", None) == 404:
            return False
        raise TwilioVerifyProviderError(
            status=getattr(exc, "status", None),
            code=getattr(exc, "code", None),
        ) from exc
    except (twilio_exception, request_exception) as exc:
        raise TwilioVerifyProviderError() from exc
    return getattr(result, "status", None) == "approved"
