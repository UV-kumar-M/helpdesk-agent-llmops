"""Offline, deterministic tests for benchmark aggregation and the CLI helpers."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import SecretStr

from helpdesk_mcp.benchmark import (
    COST_OFFLINE_LABEL,
    build_summary,
    build_workload,
    format_table,
    p95_latency_ms,
    run_benchmark,
    summarize,
)
from helpdesk_mcp.client_agent import AgentResponse, ClientAgent
from helpdesk_mcp.config import Settings


def make_response(
    tool_name: str,
    *,
    ok: bool = True,
    cache_hit: bool = False,
    latency_ms: float = 1.0,
    model_name: str = "offline-mock",
    cost_usd: float = 0.0,
) -> AgentResponse:
    """Build a response with the benchmark metadata fields set."""
    return AgentResponse(
        answer="done" if ok else "",
        tool_name=tool_name,
        arguments={},
        framed_output="",
        payload=None,
        is_error=not ok,
        token_count=0,
        compaction_count=0,
        summary="",
        model_name=model_name,
        cache_hit=cache_hit,
        latency_ms=latency_ms,
        tokens_in=10,
        tokens_out=5,
        cost_usd=cost_usd,
    )


def test_workload_includes_repeated_reads_and_gated_write() -> None:
    workload = build_workload()
    assert len(workload) == 8
    tools = [turn.tool for turn in workload]
    assert tools.count("search_kb") == 2
    assert tools.count("get_ticket") == 4
    assert tools.count("create_ticket") == 2
    assert workload[4].arguments["approved"] is False
    assert workload[5].arguments["approved"] is True


def test_p95_uses_nearest_rank() -> None:
    assert p95_latency_ms([]) == 0.0
    assert p95_latency_ms([10, 1, 3]) == 10.0
    assert p95_latency_ms([1, 2, 3, 4]) == 4.0
    assert p95_latency_ms([-5, 2]) == 2.0


def test_summarize_computes_all_metrics() -> None:
    workload = build_workload()
    responses = [
        make_response("search_kb"),
        make_response("search_kb", cache_hit=True, latency_ms=3.0),
        make_response("get_ticket", latency_ms=5.0, cost_usd=0.001),
        make_response("get_ticket", cache_hit=True, latency_ms=2.0, cost_usd=0.001),
        make_response("create_ticket", model_name="strong", cost_usd=0.002),
        make_response("create_ticket", model_name="strong", cost_usd=0.002),
        make_response("get_ticket", model_name="cheap", cost_usd=0.001),
        make_response("get_ticket", model_name="cheap", cache_hit=True, cost_usd=0.001),
    ]
    metrics = summarize(responses, workload)

    assert metrics.success_rate == 100.0
    assert metrics.cache_hits == 3
    assert metrics.cache_hit_rate == 50.0
    assert metrics.cost_per_task_usd == 0.001
    assert metrics.p95_latency_ms == 5.0
    assert metrics.model_mix == {"cheap": 2, "offline-mock": 4, "strong": 2}


def test_table_labels_offline_cost_clearly() -> None:
    workload = build_workload()
    responses = [make_response(turn.tool or "search_kb") for turn in workload]
    metrics = summarize(responses, workload)
    summary = build_summary("offline", metrics, metrics, workload_size=len(workload))
    table = format_table(summary)

    assert COST_OFFLINE_LABEL in table
    for metric in ("success_rate", "cost_per_task_usd", "p95_latency_ms", "cache_hit_rate"):
        assert metric in table
    assert "model_mix" in table
    assert summary["cost_label"] == COST_OFFLINE_LABEL
    assert summary["deltas"]["cache_hit_rate"] == 0.0


async def test_agent_attaches_routing_and_cache_metadata() -> None:
    settings = Settings(
        _env_file=None, mcp_auth_token=SecretStr("benchmark-metadata-token")
    )
    async with ClientAgent(settings=settings) as agent:
        first = await agent.search("password MFA rotation", top_k=2)
        repeated = await agent.search("password MFA rotation", top_k=2)

    for response in (first, repeated):
        assert response.model_name == "offline-mock"
        assert response.latency_ms >= 0.0
        assert response.tokens_in > 0
        assert response.tokens_out > 0
        assert response.cost_usd == 0.0
    assert first.cache_hit is False
    assert repeated.cache_hit is True


async def test_offline_benchmark_writes_report(tmp_path: Path) -> None:
    output = tmp_path / "reports" / "benchmark_summary.json"
    summary = await run_benchmark(mode="offline", output=output)

    assert summary["mode"] == "offline"
    assert summary["workload_size"] == 8
    assert summary["variants"]["baseline"]["success_rate"] == 100.0
    assert summary["variants"]["optimized"]["success_rate"] == 100.0
    assert summary["variants"]["baseline"]["cache_hit_rate"] == 0.0
    assert summary["variants"]["optimized"]["cache_hit_rate"] > 0.0
    assert summary["variants"]["baseline"]["cost_per_task_usd"] == 0.0
    assert summary["variants"]["optimized"]["cost_per_task_usd"] == 0.0
    assert summary["variants"]["optimized"]["model_mix"] == {"offline-mock": 8}

    written = json.loads(output.read_text(encoding="utf-8"))
    assert written == summary
    assert COST_OFFLINE_LABEL in format_table(summary)
