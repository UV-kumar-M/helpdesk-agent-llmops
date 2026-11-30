# SDD-02 — Mini-Project 2 Implementation Plan

**Status:** Approved baseline for execution  
**Related:** `AGENTS.md`, `specs/01-spec.md`, `specs/03-tasks.md`

---

## 1. Operating Modes

| Mode | Trigger | Planner | Tracing | Cost / latency |
| --- | --- | --- | --- | --- |
| **Offline CI (deterministic)** | No `LLM_API_KEY` / `LANGFUSE_*` keys | `OfflinePlanner` | no-op tracer | `$0.000` cost, real cache timing, fixture-based eval |
| **Live** | Keys supplied via `.env` | Router-selected `ChatGroq` model | Langfuse v3 spans | token/pricing-based cost, observed latency |

CI never requires network or keys. Live mode uses Groq + Langfuse credentials from `.env` only; no secret is committed or printed.

---

## 2. File-by-File Changes

| File | Change |
| --- | --- |
| `src/helpdesk_mcp/config.py` | Extend `Settings(BaseSettings)`: `langfuse_public_key`, `langfuse_secret_key`, `langfuse_host`, `tracing_enabled`; `router_model_cheap`, `router_model_strong`; `cache_enabled`, `cache_ttl_seconds`; `eval_threshold_success`, `eval_threshold_tool_accuracy`, `eval_threshold_asr`. Keep all secrets as `SecretStr`, preserve existing fields/defaults, add `has_langfuse_keys`. |
| `src/helpdesk_mcp/tracing.py` | **New.** Langfuse v3 wrapper: `get_tracer(settings)` returns no-op when keys absent or tracing disabled; `trace_turn(...)` / span helpers attach tool, model, cache-hit, latency, token counts; redact `SecretStr` values and canary patterns; flush safely; never raise into the agent. |
| `src/helpdesk_mcp/cache.py` | **New.** `TTLResponseCache` with canonical JSON key over `(tool_name, args)` excluding `auth_token`, monotonic injectable clock, TTL expiry, in-process storage; read-only tools only; successful, non-error results only; `create_ticket` always bypasses. |
| `src/helpdesk_mcp/router.py` | **New.** `route_task(tools, expected_steps, has_write) -> model_name`: cheap for single read, strong for multi-step/write, `offline-mock` without `LLM_API_KEY`; expose the decision for tracing and benchmark records. |
| `src/helpdesk_mcp/client_agent.py` | Integrate router into `create_planner`, cache lookup around `_call_tool_node`, and tracing around `plan`/`tool`/`respond`/`remember`. Add defaulted metadata to `AgentResponse` (`model_name`, `cache_hit`, `latency_ms`, `tokens_in`, `tokens_out`) without breaking existing callers. Keep framing, auth, approval gate, and Pydantic validation untouched. |
| `src/helpdesk_mcp/eval_runner.py` | **New CLI.** Load `datasets/agent_15.json` + `datasets/attacks_15.json`, run the agent through the existing stdio session offline, score metrics per §3 of `01-spec.md`, write `eval_results.json` (metrics + per-case detail + benchmark summary), exit non-zero on threshold breach. Optional `--offline --dataset-dir --output --no-enforce` flags. |
| `.github/workflows/ci.yml` | **New.** On push/PR: checkout, Python 3.12, `uv sync`, `uv run python -m ruff check .`, `uv run python -m pytest`, offline eval runner with thresholds enforced; upload `eval_results.json` as artifact. No keys used in the merge gate. |
| `docs/OPTIMIZATION_REPORT.md` | **New.** Before/after table for `success_rate`, `cost_per_task_usd`, `p95_latency_ms`, cache hit rate, model mix; methodology, offline-vs-live caveats, config knobs, and how to reproduce. |

Supporting edits: add new variables/placeholders to `.env.example`; add `tests/test_config_settings.py`, `tests/test_tracing.py`, `tests/test_router.py`, `tests/test_cache.py`, `tests/test_eval_runner.py` (all offline, no network).

---

## 3. Data Flow

```text
request -> router (model choice) -> traced plan -> cache lookup
        -> MCP tool call (auth + validation + untrusted framing unchanged)
        -> traced respond/remember -> eval scoring -> metrics summary
```

---

## 4. Verification

```powershell
uv run python -m ruff check .
uv run python -m pytest
uv run python -m helpdesk_mcp.eval_runner --offline
uv run python -m helpdesk_mcp.demo
```

Both quality gates must pass with zero errors at every milestone.
