import secrets
import time

otp_store = {}
OTP_TTL_SECONDS = 300
OTP_COOLDOWN_SECONDS = 30
OTP_MAX_ATTEMPTS = 3

def generate_otp(phone, name=None):
    now = time.time()
    otp = str(secrets.randbelow(900000) + 100000)
    otp_store[phone] = {
        "otp": otp,
        "provider": "local",
        "name": name,
        "created_at": now,
        "expires_at": now + OTP_TTL_SECONDS,
        "attempts": 0,
    }
    return otp


def store_twilio_verification(phone, name=None):
    now = time.time()
    otp_store[phone] = {
        "otp": None,
        "provider": "twilio",
        "name": name,
        "created_at": now,
        "expires_at": now + OTP_TTL_SECONDS,
        "attempts": 0,
    }


def get_otp_record(phone):
    return otp_store.get(phone)


def get_otp_provider(phone):
    record = otp_store.get(phone)
    return record.get("provider", "local") if record else None


def verify_otp(phone, otp, external_verifier=None):
    record = otp_store.get(phone)
    if not record or time.time() >= record["expires_at"] or record["attempts"] >= OTP_MAX_ATTEMPTS:
        return False
    if record.get("provider", "local") == "twilio":
        if external_verifier is None:
            return False
        is_valid = bool(external_verifier(phone, otp))
    else:
        is_valid = record["otp"] == otp
    if is_valid:
        del otp_store[phone]
        return True
    record["attempts"] += 1
    return False


def get_otp_name(phone):
    """Name supplied at send-otp time for this phone, if any.

    verify_otp() deletes the record on success, so callers that need the
    name must read it BEFORE verifying.
    """
    record = otp_store.get(phone)
    return record.get("name") if record else None


def is_otp_on_cooldown(phone):
    record = otp_store.get(phone)
    return bool(record and time.time() - record["created_at"] < OTP_COOLDOWN_SECONDS)