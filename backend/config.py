"""Validated application settings shared by backend entry points."""

from dataclasses import dataclass
import os
from typing import Optional
from urllib.parse import urlsplit


_DEVELOPMENT_JWT_SECRET = "dev-jwt-secret-change-me"
_APP_ENVIRONMENTS = {"development", "test", "production"}
_PLACEHOLDER_SECRET_MARKERS = (
    "replace-with",
    "change-me",
    "your-secret",
    "placeholder",
    "example-secret",
)


@dataclass(frozen=True)
class Settings:
    app_env: str
    jwt_secret: str
    jwt_algorithm: str
    access_token_expire_minutes: int
    livekit_url: Optional[str]
    livekit_api_key: Optional[str]
    livekit_api_secret: Optional[str]


def _is_placeholder(value):
    lowered = value.lower()
    return any(marker in lowered for marker in _PLACEHOLDER_SECRET_MARKERS)


def load_settings(environ=None):
    """Load settings, allowing development defaults only when explicitly selected."""
    environ = os.environ if environ is None else environ
    app_env = str(environ.get("APP_ENV", "production")).strip().lower()
    if app_env not in _APP_ENVIRONMENTS:
        raise RuntimeError(
            "APP_ENV must be one of: development, test, production"
        )

    jwt_secret = environ.get("JWT_SECRET")
    if app_env == "development":
        jwt_secret = jwt_secret or _DEVELOPMENT_JWT_SECRET
    elif (
        not jwt_secret
        or jwt_secret == _DEVELOPMENT_JWT_SECRET
        or len(jwt_secret) < 32
        or len(set(jwt_secret)) < 8
        or any(marker in jwt_secret.lower() for marker in _PLACEHOLDER_SECRET_MARKERS)
    ):
        raise RuntimeError(
            "JWT_SECRET must be a non-placeholder secret of at least 32 "
            "characters with at least 8 distinct characters outside development"
        )

    jwt_algorithm = str(environ.get("JWT_ALGORITHM", "HS256")).strip().upper()
    if jwt_algorithm != "HS256":
        raise RuntimeError("JWT_ALGORITHM must be HS256")

    try:
        access_token_expire_minutes = int(
            environ.get("ACCESS_TOKEN_EXPIRE_MINUTES", "60")
        )
    except (TypeError, ValueError) as exc:
        raise RuntimeError("ACCESS_TOKEN_EXPIRE_MINUTES must be a positive integer") from exc
    if access_token_expire_minutes <= 0:
        raise RuntimeError("ACCESS_TOKEN_EXPIRE_MINUTES must be a positive integer")

    livekit_url = str(environ.get("LIVEKIT_URL", "")).strip()
    livekit_api_key = str(environ.get("LIVEKIT_API_KEY", "")).strip()
    livekit_api_secret = str(environ.get("LIVEKIT_API_SECRET", "")).strip()
    livekit_values = (livekit_url, livekit_api_key, livekit_api_secret)
    livekit_configured = all(livekit_values) and not any(
        _is_placeholder(value) for value in livekit_values
    )
    livekit_values_are_placeholders = all(
        not value or _is_placeholder(value) for value in livekit_values
    )

    if app_env == "production" and not livekit_configured:
        raise RuntimeError(
            "LIVEKIT_URL, LIVEKIT_API_KEY, and LIVEKIT_API_SECRET are required "
            "in production"
        )
    if any(livekit_values) and not livekit_configured and not livekit_values_are_placeholders:
        raise RuntimeError(
            "LIVEKIT_URL, LIVEKIT_API_KEY, and LIVEKIT_API_SECRET must be "
            "configured together"
        )
    if livekit_configured:
        try:
            parsed_livekit_url = urlsplit(livekit_url)
            _ = parsed_livekit_url.port
        except ValueError as exc:
            raise RuntimeError("LIVEKIT_URL must be a valid ws:// or wss:// URL") from exc
        if (
            parsed_livekit_url.scheme not in {"ws", "wss"}
            or not parsed_livekit_url.hostname
            or parsed_livekit_url.username
            or parsed_livekit_url.password
            or parsed_livekit_url.query
            or parsed_livekit_url.fragment
        ):
            raise RuntimeError("LIVEKIT_URL must be a valid ws:// or wss:// URL")
        if app_env == "production" and parsed_livekit_url.scheme != "wss":
            raise RuntimeError("LIVEKIT_URL must use wss:// in production")
    else:
        livekit_url = None
        livekit_api_key = None
        livekit_api_secret = None

    return Settings(
        app_env=app_env,
        jwt_secret=jwt_secret,
        jwt_algorithm=jwt_algorithm,
        access_token_expire_minutes=access_token_expire_minutes,
        livekit_url=livekit_url,
        livekit_api_key=livekit_api_key,
        livekit_api_secret=livekit_api_secret,
    )


settings = load_settings()
APP_ENV = settings.app_env
