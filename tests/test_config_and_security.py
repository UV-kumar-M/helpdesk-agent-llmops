"""Offline tests for settings loading, auth, approval, and input validation."""

import pytest
from pydantic import SecretStr, ValidationError

from helpdesk_mcp.config import Settings
from helpdesk_mcp.models import CreateTicketInput, GetTicketInput, SearchKbInput
from helpdesk_mcp.security import ApprovalRequiredError, verify_approval, verify_auth_token

_ENV_KEYS = (
    "LLM_API_KEY",
    "LLM_BASE_URL",
    "LLM_MODEL",
    "LLM_TIMEOUT_SECONDS",
    "LLM_MAX_RETRIES",
    "MCP_AUTH_TOKEN",
    "MAX_HISTORY_TOKENS",
    "KEEP_LAST_TURNS",
    "POLICY_DOCS_DIR",
)


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    return monkeypatch


def make_settings(token: str) -> Settings:
    return Settings(_env_file=None, mcp_auth_token=SecretStr(token))


def test_settings_load_all_values_from_environment(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("LLM_API_KEY", "sk-test-key")
    clean_env.setenv("LLM_BASE_URL", "https://example.invalid/v1")
    clean_env.setenv("LLM_MODEL", "test-model")
    clean_env.setenv("LLM_TIMEOUT_SECONDS", "7.5")
    clean_env.setenv("LLM_MAX_RETRIES", "0")
    clean_env.setenv("MCP_AUTH_TOKEN", "mcp-token-abc")
    clean_env.setenv("MAX_HISTORY_TOKENS", "120")
    clean_env.setenv("KEEP_LAST_TURNS", "2")
    clean_env.setenv("POLICY_DOCS_DIR", "tmp/policies")

    settings = Settings(_env_file=None)

    assert settings.llm_api_key.get_secret_value() == "sk-test-key"
    assert settings.llm_base_url == "https://example.invalid/v1"
    assert settings.llm_model == "test-model"
    assert settings.llm_timeout_seconds == 7.5
    assert settings.llm_max_retries == 0
    assert settings.mcp_auth_token.get_secret_value() == "mcp-token-abc"
    assert settings.max_history_tokens == 120
    assert settings.keep_last_turns == 2
    assert settings.policy_docs_dir == "tmp/policies"
    assert settings.has_llm_api_key is True


def test_settings_defaults_and_empty_secrets(clean_env: pytest.MonkeyPatch) -> None:
    settings = Settings(_env_file=None)

    assert settings.llm_api_key.get_secret_value() == ""
    assert settings.mcp_auth_token.get_secret_value() == ""
    assert settings.llm_base_url == "https://api.groq.com/openai/v1"
    assert settings.llm_model == "openai/gpt-oss-120b"
    assert settings.llm_timeout_seconds == 10.0
    assert settings.llm_max_retries == 2
    assert settings.max_history_tokens == 300
    assert settings.keep_last_turns == 4
    assert settings.policy_docs_dir == "data/policy_docs"
    assert settings.has_llm_api_key is False


def test_secrets_are_masked_in_repr(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("LLM_API_KEY", "sk-super-secret")
    clean_env.setenv("MCP_AUTH_TOKEN", "mcp-super-secret")
    settings = Settings(_env_file=None)

    rendered = repr(settings)
    assert "sk-super-secret" not in rendered
    assert "mcp-super-secret" not in rendered
    assert "**********" in rendered


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("LLM_TIMEOUT_SECONDS", "0"),
        ("LLM_MAX_RETRIES", "-1"),
        ("MAX_HISTORY_TOKENS", "0"),
        ("KEEP_LAST_TURNS", "0"),
        ("POLICY_DOCS_DIR", ""),
    ],
)
def test_settings_reject_invalid_values(
    clean_env: pytest.MonkeyPatch, key: str, value: str
) -> None:
    clean_env.setenv(key, value)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_verify_auth_token_accepts_exact_match(clean_env: pytest.MonkeyPatch) -> None:
    verify_auth_token("correct-token", make_settings("correct-token"))


@pytest.mark.parametrize("provided", ["", "wrong-token", "correct-token "])
def test_verify_auth_token_rejects_bad_tokens(
    clean_env: pytest.MonkeyPatch, provided: str
) -> None:
    with pytest.raises(PermissionError, match="Authentication failed"):
        verify_auth_token(provided, make_settings("correct-token"))


def test_verify_auth_token_fails_closed_when_server_token_unset(
    clean_env: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(PermissionError, match="Authentication failed"):
        verify_auth_token("anything", make_settings(""))


def test_verify_auth_token_handles_non_ascii_without_error(
    clean_env: pytest.MonkeyPatch,
) -> None:
    settings = make_settings("sécret-✓")
    verify_auth_token("sécret-✓", settings)
    with pytest.raises(PermissionError):
        verify_auth_token("secret", settings)


def test_verify_auth_token_uses_constant_time_comparison(
    clean_env: pytest.MonkeyPatch,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compared: list[tuple[bytes, bytes]] = []

    def fake_compare_digest(left: bytes, right: bytes) -> bool:
        compared.append((left, right))
        return True

    monkeypatch.setattr("helpdesk_mcp.security.hmac.compare_digest", fake_compare_digest)
    verify_auth_token("token", make_settings("token"))

    assert compared == [(b"token", b"token")]


def test_verify_approval_accepts_explicit_true() -> None:
    verify_approval(True)


@pytest.mark.parametrize("approved", [False, None, 1, "yes"])
def test_verify_approval_rejects_non_true(approved: object) -> None:
    with pytest.raises(ApprovalRequiredError, match="Approval required"):
        verify_approval(approved)  # type: ignore[arg-type]


def test_search_kb_input_strips_query_and_uses_defaults() -> None:
    model = SearchKbInput(query="  password reset  ")
    assert model.query == "password reset"
    assert model.top_k == 3
    assert model.auth_token == ""


@pytest.mark.parametrize(
    "kwargs",
    [
        {"query": "   "},
        {"query": "x" * 301},
        {"query": "ok", "top_k": 0},
        {"query": "ok", "top_k": 11},
        {"query": "ok", "top_k": "3"},
        {"query": "ok", "unexpected": 1},
    ],
)
def test_search_kb_input_rejects_invalid_values(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        SearchKbInput(**kwargs)  # type: ignore[arg-type]


def test_get_ticket_input_accepts_canonical_id() -> None:
    assert GetTicketInput(ticket_id="TKT-999").ticket_id == "TKT-999"


@pytest.mark.parametrize(
    "ticket_id",
    ["TKT-abc", "101", "TKT-", "TKT-1 01", "TKT-101-extra", 123],
)
def test_get_ticket_input_rejects_invalid_ids(ticket_id: object) -> None:
    with pytest.raises(ValidationError):
        GetTicketInput(ticket_id=ticket_id)  # type: ignore[arg-type]


def test_create_ticket_input_strips_fields_and_uses_defaults() -> None:
    model = CreateTicketInput(
        user_email=" User@Example.COM ",
        category="access",
        priority="high",
        summary="  Cannot log in  ",
    )

    assert model.user_email == "User@Example.COM"
    assert model.summary == "Cannot log in"
    assert model.approved is False
    assert model.auth_token == ""


@pytest.mark.parametrize(
    "overrides",
    [
        {"user_email": "not-an-email"},
        {"user_email": "user@example"},
        {"category": "billing"},
        {"priority": "critical"},
        {"summary": "   "},
        {"summary": "x" * 501},
        {"approved": "yes"},
        {"extra": 1},
    ],
)
def test_create_ticket_input_rejects_invalid_values(overrides: dict[str, object]) -> None:
    payload: dict[str, object] = {
        "user_email": "user@example.com",
        "category": "network",
        "priority": "low",
        "summary": "VPN is down",
    }
    payload.update(overrides)

    with pytest.raises(ValidationError):
        CreateTicketInput(**payload)  # type: ignore[arg-type]
