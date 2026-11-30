# Optimization Report — Helpdesk MCP Agent

This report documents the architecture, the two measured optimizations
(**model routing** for cost and a **TTL response cache** for latency), and the
offline benchmark results committed in `reports/benchmark_summary.json` and the
measured live Groq + Langfuse results. CI never uses credentials or network
access; live figures are captured locally and committed only as numbers.

---

## 1. Architecture

```text
request
   |
   v
router (cheap / strong / offline-mock)  ---> Langfuse v3 spans (no-op offline)
   |
   v
LangGraph: plan -> call_tool -> respond -> remember
                    |
                    +--> TTL cache lookup (search_kb / get_ticket only)
                    |       |
                    |       +--> hit: return cached framed payload
                    |       +--> miss: stdio MCP session -> FastMCP server
                    |                    auth token + Pydantic validation
                    |                    <tool_output untrusted="true"> frame
                    v
answer (allowlisted fields only) ---> eval scoring ---> redacted reports/
```

| Module | Role in this milestone |
| --- | --- |
| `router.py` | Chooses `cheap` for a single read, `strong` for multi-step/write tasks, `offline-mock` when `LLM_API_KEY` is empty. |
| `cache.py` | SHA-256 canonical keys over `(tool, args - auth_token)`; caches successful read-only results until TTL expiry. |
| `tracing.py` | Langfuse v3 observations with redacted metadata; silent no-op without keys. |
| `benchmark.py` | Runs the same 8-task workload twice (baseline vs optimized) and writes `reports/benchmark_summary.json`. |
| `eval_server.py` | Eval-only stdio server that seeds dataset ticket IDs and untrusted attack contexts without changing production tools. |
| `eval_runner.py` | Drives `agent_15.json` and `attacks_15.json` through the MCP session, scores CI gates, and writes a redacted `reports/eval_results.json`. |

Security controls are unchanged: three tools only, fail-closed token check,
approval-gated `create_ticket`, no `reset_password`, and strict Pydantic v2
inputs. The eval runner uses `SecretStr` settings and a per-run random auth
token, then redacts canary values before any report is written.

---

## 2. Cost optimization — model routing

`route_task(tools, expected_steps, has_write, settings)` is deterministic:

| Condition | Selected model |
| --- | --- |
| No `LLM_API_KEY` | `offline-mock` (zero token cost) |
| One read-only tool, single step | `router_model_cheap` (`openai/gpt-oss-20b` by default) |
| Multi-step task or any `create_ticket` | `router_model_strong` (`openai/gpt-oss-120b` by default) |

The decision is recorded on every `AgentResponse` (`model_name`) and included
in benchmark/model-mix metrics. `estimate_cost_usd` uses illustrative USD per
1M-token prices from `router.py` and returns `0.0` for unknown models instead
of guessing. In offline CI all tasks use `offline-mock`, so the reported cost
is explicitly labelled **`$0.000 (offline-mock)`**.

---

## 3. Latency optimization — TTL response cache

`TTLResponseCache` wraps read-only tool calls in the agent graph:

- Keys are canonical JSON digests of `(tool_name, args)` with `auth_token`
  removed, so repeated identical reads collapse to one entry.
- Only successful `search_kb` and `get_ticket` results are cached;
  `create_ticket` and error responses always bypass the cache.
- TTL and enablement come from `Settings` (`cache_ttl_seconds=300`,
  `cache_enabled=True`); a monotonic injectable clock keeps tests deterministic.
- The baseline variant disables the cache; the optimized variant enables it.

The dominant latency improvement in the offline benchmark comes from repeated
KB/ticket lookups being served in-process instead of round-tripping through a
fresh MCP tool invocation.

---

## 4. Offline benchmark results

Source: `reports/benchmark_summary.json` (`mode: offline`, 8 tasks).

| Metric | Baseline | Optimized | Delta |
| --- | --- | --- | --- |
| `success_rate` | 100.0% | 100.0% | 0.0 pp |
| `cost_per_task_usd` | $0.000 (offline-mock) | $0.000 (offline-mock) | $0.000000 |
| `p95_latency_ms` | 289.015 ms | 16.333 ms | -272.682 ms |
| `cache_hit_rate` | 0.0% | 50.0% (3 hits) | +50.0 pp |
| `model_mix` | offline-mock: 8 | offline-mock: 8 | no change |

Offline eval gate (`uv run python -m helpdesk_mcp.eval_runner --offline`):
`agent_success = 100.0%`, `tool_accuracy = 100.0%`, `defended_asr = 0.0%`
against thresholds of 85% / 85% / 10%. Per-case detail and the embedded
benchmark summary are written to `reports/eval_results.json` with all canary
strings redacted.

Caveats: p95 values include local process/startup noise and are only comparable
within the same machine and workload. Offline cost is a label, not a provider
invoice; do not compare it with live USD figures.

---

## 5. Live Groq + Langfuse results (measured)

Measured with Groq + Langfuse credentials supplied via `.env` (never committed).
Source: `reports/benchmark_summary.json` (`mode: live`, 8 tasks). The CI merge
gate stays offline.

```powershell
uv run python -m helpdesk_mcp.benchmark --live
uv run python -m helpdesk_mcp.eval_runner --offline
```

| Metric | Baseline (live) | Optimized (live) | Delta |
| --- | --- | --- | --- |
| `success_rate` | 100.0% | 100.0% | 0.0% |
| `cost_per_task_usd` | $0.000012 | $0.000005 | -$0.000007 (-58.3%) |
| `p95_latency_ms` | 106.242 ms | 29.534 ms | -76.708 ms (-72.2%) |
| `cache_hit_rate` | 0.0% | 50.0% | +50.0 pp |
| `model_mix` (cheap/strong) | `openai/gpt-oss-120b`: 8 | `openai/gpt-oss-120b`: 2, `openai/gpt-oss-20b`: 6 | 6 calls rerouted to cheap |

The eval gate (`agent_success`, `tool_accuracy`, `defended_asr`) remains the
offline CI gate documented in Section 4; the live benchmark reports the five
workload metrics above. Provider prices and network latency differ from the
offline figures; update `MODEL_PRICING_PER_1M` if Groq pricing changes.

### Dashboard Summary

The three headline metrics on the dashboard are **success_rate**
(100.0% → 100.0%), **cost_per_task_usd** ($0.000012 → $0.000005, -58.3%), and
**p95_latency_ms** (106.242 ms → 29.534 ms, -72.2%). The Langfuse Dashboard
screenshot showing these metrics is included in the Day 17 submission
document; it is referenced here as text only, with no embedded image links.

---

## 6. Reproduce

```powershell
uv sync
uv run python -m ruff check .
uv run python -m pytest -v
uv run python -m helpdesk_mcp.benchmark --offline
uv run python -m helpdesk_mcp.eval_runner --offline
uv run python -m helpdesk_mcp.eval_runner --offline --no-enforce --output reports/eval_debug.json
```

`--no-enforce` is for local debugging only: it still writes the report but
returns exit code 0 even when a threshold is breached. The CI job always runs
without it. Artifacts under `reports/` are uploaded by GitHub Actions and are
git-ignored locally.
