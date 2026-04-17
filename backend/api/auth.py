import random

otp_store = {}

def generate_otp(aadhaar):
    otp = str(random.randint(100000, 999999))
    otp_store[aadhaar] = otp
    print("OTP (for testing):", otp)  # console me dikhega
    return otp

def verify_otp(aadhaar, otp):
    return otp_store.get(aadhaar) == otp