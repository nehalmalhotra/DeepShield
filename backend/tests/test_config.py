import pytest

from config import load_settings


def test_missing_environment_defaults_to_secure_production_and_requires_secret():
    with pytest.raises(RuntimeError, match="JWT_SECRET"):
        load_settings({})


@pytest.mark.parametrize("app_env", ["", "dev", "staging", "invalid"])
def test_invalid_app_environment_is_rejected(app_env):
    with pytest.raises(RuntimeError, match="APP_ENV"):
        load_settings({"APP_ENV": app_env})


@pytest.mark.parametrize(
    "secret",
    [
        "",
        "short",
        "a" * 64,
        "replace-with-a-random-development-secret",
        "dev-jwt-secret-change-me",
    ],
)
def test_weak_or_placeholder_production_secrets_are_rejected(secret):
    with pytest.raises(RuntimeError, match="JWT_SECRET"):
        load_settings({"APP_ENV": "production", "JWT_SECRET": secret})


def test_valid_production_configuration_is_accepted():
    settings = load_settings({
        "APP_ENV": "production",
        "JWT_SECRET": "A1b2C3d4E5f6G7h8J9k0LmN1o2P3q4R5",
        "JWT_ALGORITHM": "HS256",
        "ACCESS_TOKEN_EXPIRE_MINUTES": "45",
        "LIVEKIT_URL": "wss://livekit.example.test",
        "LIVEKIT_API_KEY": "unit-test-livekit-key",
        "LIVEKIT_API_SECRET": "unit-test-livekit-secret",
    })

    assert settings.app_env == "production"
    assert settings.jwt_secret == "A1b2C3d4E5f6G7h8J9k0LmN1o2P3q4R5"
    assert settings.access_token_expire_minutes == 45
    assert settings.livekit_url == "wss://livekit.example.test"
    assert settings.livekit_api_key == "unit-test-livekit-key"
    assert settings.livekit_api_secret == "unit-test-livekit-secret"


@pytest.mark.parametrize(
    "missing",
    ["LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET"],
)
def test_production_requires_all_livekit_settings(missing):
    settings = {
        "APP_ENV": "production",
        "JWT_SECRET": "A1b2C3d4E5f6G7h8J9k0LmN1o2P3q4R5",
        "LIVEKIT_URL": "wss://livekit.example.test",
        "LIVEKIT_API_KEY": "unit-test-livekit-key",
        "LIVEKIT_API_SECRET": "unit-test-livekit-secret",
    }
    settings.pop(missing)

    with pytest.raises(RuntimeError, match="LIVEKIT_URL"):
        load_settings(settings)


def test_production_requires_secure_livekit_websocket_url():
    with pytest.raises(RuntimeError, match="wss"):
        load_settings({
            "APP_ENV": "production",
            "JWT_SECRET": "A1b2C3d4E5f6G7h8J9k0LmN1o2P3q4R5",
            "LIVEKIT_URL": "ws://livekit.example.test",
            "LIVEKIT_API_KEY": "unit-test-livekit-key",
            "LIVEKIT_API_SECRET": "unit-test-livekit-secret",
        })


def test_development_can_start_without_livekit_and_rejects_placeholder_credentials():
    settings = load_settings({
        "APP_ENV": "development",
        "LIVEKIT_URL": "",
        "LIVEKIT_API_KEY": "replace-with-livekit-api-key",
        "LIVEKIT_API_SECRET": "replace-with-livekit-api-secret",
    })

    assert settings.livekit_url is None
    assert settings.livekit_api_key is None
    assert settings.livekit_api_secret is None


def test_development_fallback_requires_explicit_development_environment():
    settings = load_settings({"APP_ENV": "development"})
    assert settings.jwt_secret == "dev-jwt-secret-change-me"


def test_unsupported_jwt_algorithm_is_rejected():
    with pytest.raises(RuntimeError, match="JWT_ALGORITHM"):
        load_settings({
            "APP_ENV": "production",
            "JWT_SECRET": "A1b2C3d4E5f6G7h8J9k0LmN1o2P3q4R5",
            "JWT_ALGORITHM": "none",
        })


@pytest.mark.parametrize("expiry", ["0", "-1", "invalid"])
def test_invalid_access_token_expiry_is_rejected(expiry):
    with pytest.raises(RuntimeError, match="ACCESS_TOKEN_EXPIRE_MINUTES"):
        load_settings({
            "APP_ENV": "production",
            "JWT_SECRET": "A1b2C3d4E5f6G7h8J9k0LmN1o2P3q4R5",
            "ACCESS_TOKEN_EXPIRE_MINUTES": expiry,
        })
