import random
import time

otp_store = {}
OTP_TTL_SECONDS = 300
OTP_COOLDOWN_SECONDS = 30
OTP_MAX_ATTEMPTS = 3

def generate_otp(phone):
    now = time.time()
    otp = str(random.randint(100000, 999999))
    otp_store[phone] = {
        "otp": otp,
        "created_at": now,
        "expires_at": now + OTP_TTL_SECONDS,
        "attempts": 0,
    }
    print("OTP (for testing):", otp)  # console me dikhega
    return otp

def verify_otp(phone, otp):
    record = otp_store.get(phone)
    if not record or time.time() >= record["expires_at"] or record["attempts"] >= OTP_MAX_ATTEMPTS:
        return False
    if record["otp"] == otp:
        del otp_store[phone]
        return True
    record["attempts"] += 1
    return False


def is_otp_on_cooldown(phone):
    record = otp_store.get(phone)
    return bool(record and time.time() - record["created_at"] < OTP_COOLDOWN_SECONDS)