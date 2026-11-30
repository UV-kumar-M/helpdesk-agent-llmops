"""Offline, deterministic tests for the M1 settings extensions."""

from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

from helpdesk_mcp.config import Settings

ROOT = Path(__file__).resolve().parents[1]
ENV_KEYS = (
    "LLM_API_KEY",
    "LLM_BASE_URL",
    "LLM_MODEL",
    "LLM_TIMEOUT_SECONDS",
    "LLM_MAX_RETRIES",
    "MCP_AUTH_TOKEN",
    "MAX_HISTORY_TOKENS",
    "KEEP_LAST_TURNS",
    "POLICY_DOCS_DIR",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_BASE_URL",
    "TRACING_ENABLED",
    "ROUTER_MODEL_CHEAP",
    "ROUTER_MODEL_STRONG",
    "CACHE_ENABLED",
    "CACHE_TTL_SECONDS",
    "EVAL_THRESHOLD_SUCCESS",
    "EVAL_THRESHOLD_TOOL_ACCURACY",
    "EVAL_THRESHOLD_ASR",
)

NEW_ENV_KEYS = (
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_BASE_URL",
    "TRACING_ENABLED",
    "ROUTER_MODEL_CHEAP",
    "ROUTER_MODEL_STRONG",
    "CACHE_ENABLED",
    "CACHE_TTL_SECONDS",
    "EVAL_THRESHOLD_SUCCESS",
    "EVAL_THRESHOLD_TOOL_ACCURACY",
    "EVAL_THRESHOLD_ASR",
)


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    return monkeypatch


def test_m1_defaults_are_safe_and_offline(clean_env: pytest.MonkeyPatch) -> None:
    settings = Settings(_env_file=None)

    assert settings.langfuse_public_key.get_secret_value() == ""
    assert settings.langfuse_secret_key.get_secret_value() == ""
    assert settings.langfuse_base_url == "https://cloud.langfuse.com"
    assert settings.tracing_enabled is True
    assert settings.router_model_cheap == "openai/gpt-oss-20b"
    assert settings.router_model_strong == "openai/gpt-oss-120b"
    assert settings.cache_enabled is True
    assert settings.cache_ttl_seconds == 300
    assert settings.eval_threshold_success == 85.0
    assert settings.eval_threshold_tool_accuracy == 85.0
    assert settings.eval_threshold_asr == 10.0
    assert settings.has_langfuse_keys is False


def test_m1_values_load_from_environment(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("LANGFUSE_PUBLIC_KEY", "pk-test-public")
    clean_env.setenv("LANGFUSE_SECRET_KEY", "sk-test-secret-value")
    clean_env.setenv("LANGFUSE_BASE_URL", "https://langfuse.example.invalid")
    clean_env.setenv("TRACING_ENABLED", "false")
    clean_env.setenv("ROUTER_MODEL_CHEAP", "mock/cheap")
    clean_env.setenv("ROUTER_MODEL_STRONG", "mock/strong")
    clean_env.setenv("CACHE_ENABLED", "false")
    clean_env.setenv("CACHE_TTL_SECONDS", "42")
    clean_env.setenv("EVAL_THRESHOLD_SUCCESS", "91.5")
    clean_env.setenv("EVAL_THRESHOLD_TOOL_ACCURACY", "80")
    clean_env.setenv("EVAL_THRESHOLD_ASR", "5.5")

    settings = Settings(_env_file=None)

    assert settings.langfuse_public_key.get_secret_value() == "pk-test-public"
    assert settings.langfuse_secret_key.get_secret_value() == "sk-test-secret-value"
    assert settings.langfuse_base_url == "https://langfuse.example.invalid"
    assert settings.tracing_enabled is False
    assert settings.router_model_cheap == "mock/cheap"
    assert settings.router_model_strong == "mock/strong"
    assert settings.cache_enabled is False
    assert settings.cache_ttl_seconds == 42
    assert settings.eval_threshold_success == 91.5
    assert settings.eval_threshold_tool_accuracy == 80.0
    assert settings.eval_threshold_asr == 5.5
    assert settings.has_langfuse_keys is True


@pytest.mark.parametrize(
    ("public_key", "secret_key", "expected"),
    [
        ("", "", False),
        ("pk-only", "", False),
        ("", "sk-only", False),
        ("pk-both", "sk-both", True),
    ],
)
def test_has_langfuse_keys_requires_both_keys(
    clean_env: pytest.MonkeyPatch,
    public_key: str,
    secret_key: str,
    expected: bool,
) -> None:
    settings = Settings(
        _env_file=None,
        langfuse_public_key=SecretStr(public_key),
        langfuse_secret_key=SecretStr(secret_key),
    )

    assert settings.has_langfuse_keys is expected


def test_langfuse_keys_are_masked_in_repr(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("LANGFUSE_PUBLIC_KEY", "pk-super-secret")
    clean_env.setenv("LANGFUSE_SECRET_KEY", "sk-super-secret")

    rendered = repr(Settings(_env_file=None))

    assert "pk-super-secret" not in rendered
    assert "sk-super-secret" not in rendered
    assert "**********" in rendered


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("TRACING_ENABLED", "not-a-bool"),
        ("CACHE_ENABLED", "not-a-bool"),
        ("CACHE_TTL_SECONDS", "not-an-int"),
        ("EVAL_THRESHOLD_SUCCESS", "not-a-float"),
        ("EVAL_THRESHOLD_TOOL_ACCURACY", "not-a-float"),
        ("EVAL_THRESHOLD_ASR", "not-a-float"),
    ],
)
def test_m1_rejects_invalid_values(
    clean_env: pytest.MonkeyPatch, key: str, value: str
) -> None:
    clean_env.setenv(key, value)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_env_example_has_empty_placeholders_for_new_variables() -> None:
    lines = (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    assignments = dict(
        line.split("=", 1) for line in lines if "=" in line and not line.startswith("#")
    )

    for key in NEW_ENV_KEYS:
        assert key in assignments, f"missing placeholder for {key}"
        assert assignments[key] == "", f"{key} must be an empty placeholder"
