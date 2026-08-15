"""JWT issuance and validation for authenticated endpoints.

On successful /auth/verify-otp (or the legacy /register/verify-otp alias),
the caller gets a JWT containing the aadhaar and an expiry. All /enroll/*
and /call/* endpoints require a valid Bearer token via `require_auth`.
"""
import os
import time

import jwt

JWT_SECRET = os.getenv("JWT_SECRET", "dev-jwt-secret-change-me")
JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "60"))


class TokenError(Exception):
    """Raised when a bearer token is missing, malformed, invalid, or expired."""

    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


def issue_token(aadhaar, expire_minutes=None):
    """Issue a JWT containing the aadhaar and an expiry claim."""
    minutes = expire_minutes if expire_minutes is not None else ACCESS_TOKEN_EXPIRE_MINUTES
    payload = {
        "aadhaar": aadhaar,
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


def require_auth(authorization: str = None):
    """FastAPI dependency: validate the Bearer token, return its payload.

    Raises HTTPException(401) on missing/invalid/expired tokens. Kept as a
    plain function (not decorated) so it's importable/unit-testable without
    spinning up FastAPI; api/main.py wraps it with fastapi.Header.
    """
    from fastapi import HTTPException

    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="missing_token")

    token = authorization.split(" ", 1)[1].strip()

    try:
        return decode_token(token)
    except TokenError as exc:
        raise HTTPException(status_code=401, detail=exc.reason)
