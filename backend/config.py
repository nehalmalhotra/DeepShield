"""Validated application settings shared by backend entry points.

LiveKit runs in one of two modes, chosen by LIVEKIT_URL alone:

  * local / LAN server   e.g. wss://<LAN-IP>:5173/livekit (proxied by Vite)
  * LiveKit Cloud        wss://<project>.livekit.cloud, with the project's
                         API key and secret. The server-to-server API URL is
                         then derived (https://<project>.livekit.cloud) unless
                         LIVEKIT_API_URL is set.

The key and secret come from backend/.env (gitignored) in both modes.
"""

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
    # Server-to-server LiveKit API (only used to remove a member who went
    # red). Explicit LIVEKIT_API_URL, else derived for LiveKit Cloud, else None.
    livekit_api_url: Optional[str] = None
    # True when LIVEKIT_URL points at a LiveKit Cloud project.
    livekit_cloud: bool = False


LIVEKIT_CLOUD_DOMAIN = ".livekit.cloud"


def _is_placeholder(value):
    lowered = value.lower()
    if "<" in lowered and ">" in lowered:
        # An unfilled template value such as <LAN-IP> or <project>.
        return True
    return any(marker in lowered for marker in _PLACEHOLDER_SECRET_MARKERS)


def is_livekit_cloud_url(url):
    """True for wss://<project>.livekit.cloud (any path)."""
    try:
        host = urlsplit(url or "").hostname or ""
    except ValueError:
        return False
    return host.endswith(LIVEKIT_CLOUD_DOMAIN) and len(host) > len(LIVEKIT_CLOUD_DOMAIN)


def _livekit_api_url(environ, livekit_url):
    """The server-to-server LiveKit API URL, or None."""
    explicit = str(environ.get("LIVEKIT_API_URL", "")).strip()
    if explicit:
        try:
            parsed = urlsplit(explicit)
            _ = parsed.port
        except ValueError as exc:
            raise RuntimeError("LIVEKIT_API_URL must be a valid http(s):// URL") from exc
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise RuntimeError("LIVEKIT_API_URL must be a valid http(s):// URL")
        return explicit
    if livekit_url and is_livekit_cloud_url(livekit_url):
        return "https://" + urlsplit(livekit_url).hostname
    return None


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
    # Any unfilled template value (an unedited .env.example) means "not
    # configured": development starts without video instead of failing.
    livekit_has_placeholder = any(
        value and _is_placeholder(value) for value in livekit_values
    )

    if app_env == "production" and not livekit_configured:
        raise RuntimeError(
            "LIVEKIT_URL, LIVEKIT_API_KEY, and LIVEKIT_API_SECRET are required "
            "in production"
        )
    if any(livekit_values) and not livekit_configured and not livekit_has_placeholder:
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
        livekit_cloud = is_livekit_cloud_url(livekit_url)
        if livekit_cloud and parsed_livekit_url.scheme != "wss":
            raise RuntimeError("A LiveKit Cloud LIVEKIT_URL must use wss://")
        livekit_api_url = _livekit_api_url(environ, livekit_url)
    else:
        livekit_url = None
        livekit_api_key = None
        livekit_api_secret = None
        livekit_cloud = False
        livekit_api_url = None

    return Settings(
        app_env=app_env,
        jwt_secret=jwt_secret,
        jwt_algorithm=jwt_algorithm,
        access_token_expire_minutes=access_token_expire_minutes,
        livekit_url=livekit_url,
        livekit_api_key=livekit_api_key,
        livekit_api_secret=livekit_api_secret,
        livekit_api_url=livekit_api_url,
        livekit_cloud=livekit_cloud,
    )


settings = load_settings()
APP_ENV = settings.app_env
