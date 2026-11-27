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


# ── LiveKit Cloud ────────────────────────────────────────────────────────────

_CLOUD = {
    "APP_ENV": "development",
    "LIVEKIT_URL": "wss://deepshield-abc123.livekit.cloud",
    "LIVEKIT_API_KEY": "APIabc123XYZ",
    "LIVEKIT_API_SECRET": "s3cr3tValueFromTheCloudConsole0123456789",
}


def test_livekit_cloud_url_is_accepted_and_derives_the_api_url():
    settings = load_settings(dict(_CLOUD))
    assert settings.livekit_url == "wss://deepshield-abc123.livekit.cloud"
    assert settings.livekit_cloud is True
    assert settings.livekit_api_url == "https://deepshield-abc123.livekit.cloud"


def test_livekit_cloud_is_accepted_in_production():
    settings = load_settings({
        **_CLOUD,
        "APP_ENV": "production",
        "JWT_SECRET": "A1b2C3d4E5f6G7h8J9k0LmN1o2P3q4R5",
    })
    assert settings.livekit_cloud is True


def test_explicit_livekit_api_url_wins_over_the_derived_one():
    settings = load_settings({**_CLOUD, "LIVEKIT_API_URL": "https://api.example.test"})
    assert settings.livekit_api_url == "https://api.example.test"


def test_a_livekit_cloud_url_must_be_wss():
    with pytest.raises(RuntimeError, match="LiveKit Cloud"):
        load_settings({**_CLOUD, "LIVEKIT_URL": "ws://deepshield-abc123.livekit.cloud"})


def test_invalid_livekit_api_url_is_rejected():
    with pytest.raises(RuntimeError, match="LIVEKIT_API_URL"):
        load_settings({**_CLOUD, "LIVEKIT_API_URL": "ftp://nope"})


_LOCAL = {
    "APP_ENV": "development",
    "LIVEKIT_URL": "wss://192.168.1.20:5173/livekit",
    "LIVEKIT_API_KEY": "deepshield",
    "LIVEKIT_API_SECRET": "a-real-random-secret-0123456789abcdef",
}


def test_local_server_keeps_working_and_has_no_derived_api_url():
    settings = load_settings(dict(_LOCAL))
    assert settings.livekit_url == "wss://192.168.1.20:5173/livekit"
    assert settings.livekit_cloud is False
    assert settings.livekit_api_url is None


def test_local_server_with_explicit_api_url():
    settings = load_settings({**_LOCAL, "LIVEKIT_API_URL": "http://127.0.0.1:7880"})
    assert settings.livekit_api_url == "http://127.0.0.1:7880"


@pytest.mark.parametrize("url", [
    "wss://<project>.livekit.cloud",
    "wss://<LAN-IP>:5173/livekit",
])
def test_unfilled_template_values_count_as_not_configured(url):
    settings = load_settings({
        "APP_ENV": "development",
        "LIVEKIT_URL": url,
        "LIVEKIT_API_KEY": "<your API key>",
        "LIVEKIT_API_SECRET": "<your API secret>",
    })
    assert settings.livekit_url is None
    assert settings.livekit_api_url is None


@pytest.mark.parametrize("url,expected", [
    ("wss://proj.livekit.cloud", True),
    ("wss://proj.livekit.cloud/", True),
    ("wss://livekit.cloud", False),
    ("wss://proj.livekit.cloud.evil.test", False),
    ("wss://192.168.1.20:5173/livekit", False),
    ("", False),
])
def test_is_livekit_cloud_url(url, expected):
    from config import is_livekit_cloud_url
    assert is_livekit_cloud_url(url) is expected


def test_env_files_are_gitignored():
    """Keys live in backend/.env: it must never be committable."""
    import shutil
    import subprocess
    from pathlib import Path

    if shutil.which("git") is None:
        pytest.skip("git not available")
    repo = Path(__file__).resolve().parents[2]
    for path in ("backend/.env", ".env"):
        result = subprocess.run(["git", "check-ignore", "-q", path], cwd=repo, capture_output=True)
        if result.returncode == 128:
            pytest.skip("not a git checkout")
        assert result.returncode == 0, f"{path} is not gitignored"
    result = subprocess.run(["git", "check-ignore", "-q", "backend/.env.example"],
                            cwd=repo, capture_output=True)
    assert result.returncode == 1, "backend/.env.example should stay tracked"


def test_an_unedited_env_example_starts_in_development_without_video():
    from pathlib import Path
    from dotenv import dotenv_values

    example = Path(__file__).resolve().parents[1] / ".env.example"
    values = {k: v for k, v in dotenv_values(example).items() if v is not None}
    settings = load_settings(values)
    assert settings.app_env == "development"
    assert settings.livekit_url is None
    assert settings.livekit_api_url is None


def test_a_real_value_missing_its_partners_is_still_an_error():
    with pytest.raises(RuntimeError, match="configured together"):
        load_settings({"APP_ENV": "development", "LIVEKIT_URL": "wss://proj.livekit.cloud"})
