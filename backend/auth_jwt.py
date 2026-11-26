"""JWT issuance and validation for authenticated endpoints.

On successful /auth/verify-otp, the caller gets a JWT containing the phone and
an expiry. All /enroll/*
and /call/* endpoints require a valid Bearer token via `require_auth`.
"""
import time

import jwt

from config import settings

JWT_SECRET = settings.jwt_secret
JWT_ALGORITHM = settings.jwt_algorithm
ACCESS_TOKEN_EXPIRE_MINUTES = settings.access_token_expire_minutes


class TokenError(Exception):
    """Raised when a bearer token is missing, malformed, invalid, or expired."""

    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


def issue_token(phone, name=None, expire_minutes=None):
    """Issue a JWT containing the phone, the display name, and an expiry."""
    minutes = expire_minutes if expire_minutes is not None else ACCESS_TOKEN_EXPIRE_MINUTES
    payload = {
        "phone": phone,
        "name": name,
        "iat": int(time.time()),
        "exp": int(time.time()) + minutes * 60,
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def decode_token(token):
    """Decode and validate a JWT. Raises TokenError on any failure."""
    if not token:
        raise TokenError("missing_token")
    try:
        return jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
    except jwt.ExpiredSignatureError:
        raise TokenError("token_expired")
    except jwt.InvalidTokenError:
        raise TokenError("invalid_token")


