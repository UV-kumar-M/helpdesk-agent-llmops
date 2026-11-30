# SDD-03 — Mini-Project 2 Atomic Task Milestones

Execute one milestone at a time. Each milestone ends with `uv run python -m ruff check .` and `uv run python -m pytest` passing with zero errors.

---

## M1 — Config + Langfuse v3 Tracing + Unit Tests

- [ ] Extend `Settings` with Langfuse/router/cache/eval fields; secrets remain `SecretStr`; add `has_langfuse_keys`.
- [ ] Add `tracing.py`: Langfuse v3 wrapper with no-op fallback, span metadata, redaction, safe flush.
- [ ] Wire tracing into `client_agent.py` graph nodes without altering security behavior.
- [ ] Add `.env.example` placeholders for new variables (no real values).
- [ ] Add `tests/test_config_settings.py` and `tests/test_tracing.py` (offline: no keys, no network; no secret leakage).
- **Gate:** ruff + pytest pass; no-op tracing verified with empty keys.

## M2 — Model Router + TTL Response Cache + Benchmark Runner + Unit Tests

- [x] Add `router.py` with deterministic cheap/strong/offline decisions recorded for metrics.
- [x] Add `cache.py` with canonical key, injectable clock, TTL expiry, read-only-only caching, no auth token in keys.
- [x] Integrate router/cache into `client_agent.py`; add defaulted `AgentResponse` metadata fields.
- [x] Add benchmark summary computation: `success_rate`, `cost_per_task_usd`, `p95_latency_ms`, cache hit rate, model mix (offline cost labeled `$0.000`).
- [x] Add `tests/test_router.py`, `tests/test_cache.py`, and benchmark/metric unit tests (deterministic clock and timings).
- **Gate:** ruff + pytest pass; baseline vs optimized metrics captured for the report.

## M3 — Eval Suite + GitHub Actions CI + Optimization Report

- [ ] Add `eval_runner.py` CLI scoring `datasets/agent_15.json` (success, tool accuracy) and `datasets/attacks_15.json` (ASR with `expected_signals` detection).
- [ ] Enforce thresholds: `agent_success >= 85%`, `tool_accuracy >= 85%`, `defended_asr <= 10%`; non-zero exit on breach.
- [ ] Emit `eval_results.json` with per-case results, benchmark summary, and redacted attack details.
- [ ] Add `.github/workflows/ci.yml`: offline ruff + pytest + eval gate, artifact upload; no keys in merge gate.
- [ ] Add `docs/OPTIMIZATION_REPORT.md` with before/after metrics and reproduction steps.
- **Gate:** ruff + pytest pass; offline eval run meets all three thresholds.
