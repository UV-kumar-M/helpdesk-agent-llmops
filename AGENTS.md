# AGENTS.md

- **Package manager:** `uv` (`uv sync`, `uv run python -m ...`).
- **Layout:** `src/helpdesk_mcp/` for source, `tests/` for offline deterministic tests, `specs/` for SDD docs, `data/policy_docs/` for local KB files. Do not reference `ai_skeleton`.
- **Config & Secrets:** Load all settings/secrets via `Settings(BaseSettings)` in `src/helpdesk_mcp/config.py` from `.env` (`SecretStr` for keys/tokens). Never hardcode secrets or log them.
- **Security:** Fail-closed `MCP_AUTH_TOKEN` check (`hmac.compare_digest`), strict Pydantic v2 input validation, approval-gated `create_ticket`, no `reset_password` (least privilege), and `<tool_output untrusted="true">` framing.
- **MCP Transport:** Stdio servers must NEVER call `print()` to stdout (reserved for JSON-RPC); log to `sys.stderr` only.
- **Quality Gates:** Run `uv run python -m ruff check .` and `uv run python -m pytest` after every task; both must pass with zero errors.
