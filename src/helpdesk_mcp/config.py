"""Typed application settings loaded from the environment or a local ``.env`` file.

Secrets are represented as :class:`~pydantic.SecretStr` so they are masked in
reprs and logs. Environment variables use their full names (for example
``MCP_AUTH_TOKEN`` and ``MAX_HISTORY_TOKENS``) rather than a shared prefix.
"""

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for the helpdesk MCP server and agent."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    llm_api_key: SecretStr = Field(default_factory=lambda: SecretStr(""))
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_model: str = "openai/gpt-oss-120b"
    llm_timeout_seconds: float = Field(default=10.0, gt=0)
    llm_max_retries: int = Field(default=2, ge=0)

    mcp_auth_token: SecretStr = Field(default_factory=lambda: SecretStr(""))

    langfuse_public_key: SecretStr = SecretStr("")
    langfuse_secret_key: SecretStr = SecretStr("")
    langfuse_base_url: str = "https://cloud.langfuse.com"
    tracing_enabled: bool = True

    router_model_cheap: str = "openai/gpt-oss-20b"
    router_model_strong: str = "openai/gpt-oss-120b"

    cache_enabled: bool = True
    cache_ttl_seconds: int = 300

    eval_threshold_success: float = 85.0
    eval_threshold_tool_accuracy: float = 85.0
    eval_threshold_asr: float = 10.0

    max_history_tokens: int = Field(default=300, gt=0)
    keep_last_turns: int = Field(default=4, ge=1)
    policy_docs_dir: str = Field(default="data/policy_docs", min_length=1)

    @property
    def has_llm_api_key(self) -> bool:
        """Whether a real LLM key is configured (otherwise use offline mode)."""
        return bool(self.llm_api_key.get_secret_value())

    @property
    def has_langfuse_keys(self) -> bool:
        """Whether both Langfuse credentials are configured (tracing is opt-in by keys)."""
        return bool(
            self.langfuse_public_key.get_secret_value()
            and self.langfuse_secret_key.get_secret_value()
        )
