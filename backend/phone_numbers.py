"""One canonical form per phone number: E.164, "+91XXXXXXXXXX".

Every entry point (send-otp, verify-otp, user lookup and creation, tokens
issued before normalisation) goes through normalize_phone(), so one person
can never get two accounts from typing the same number two ways (live: a
10-digit and a +91 login created two "Nehal Malhotra" accounts).

Accepted, all for the same Indian mobile number:
  9876543210  +919876543210  +91 98765 43210  09876543210  919876543210
Spaces, hyphens, dots and parentheses are ignored.
"""
import re

COUNTRY_CODE = "91"
_SEPARATORS = re.compile(r"[\s\-.()]")


def normalize_phone(value):
    """The E.164 form of an Indian 10-digit number; ValueError otherwise."""
    if not isinstance(value, str):
        raise ValueError("phone must be a string")
    raw = _SEPARATORS.sub("", value.strip())
    if raw.startswith("+"):
        digits = raw[1:]
        if not (digits.isdigit() and digits.startswith(COUNTRY_CODE) and len(digits) == 12):
            raise ValueError("phone must be a +91 number with 10 digits")
        if digits[2] == "0":
            raise ValueError("an Indian number never starts with 0 after the prefix")
        return "+" + digits
    if not raw.isdigit():
        raise ValueError("phone must contain digits only")
    if len(raw) == 10:
        national = raw
    elif len(raw) == 11 and raw.startswith("0"):
        national = raw[1:]
    elif len(raw) == 12 and raw.startswith(COUNTRY_CODE):
        national = raw[2:]
    else:
        raise ValueError("phone must be 10 digits, optionally with 0 or +91 in front")
    if national.startswith("0"):
        raise ValueError("an Indian number never starts with 0 after the prefix")
    return f"+{COUNTRY_CODE}{national}"


def normalize_phone_or_none(value):
    try:
        return normalize_phone(value)
    except ValueError:
        return None
