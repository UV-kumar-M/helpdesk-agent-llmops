"""Baseline vs optimized benchmark for the helpdesk agent.

Run with ``uv run python -m helpdesk_mcp.benchmark``. The default ``--offline``
mode ignores LLM/Langfuse keys and uses the deterministic planner; ``--live``
loads Groq and Langfuse credentials from ``.env``. Both modes run the same
workload twice: a baseline (strong model everywhere, cache disabled) and an
optimized run (router-selected models, cache enabled). No secrets are printed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import secrets
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import SecretStr

from helpdesk_mcp.client_agent import AgentResponse, ClientAgent, UserTurn
from helpdesk_mcp.config import Settings

DEFAULT_OUTPUT = Path("reports/benchmark_summary.json")
COST_OFFLINE_LABEL = "$0.000 (offline-mock)"
COST_LIVE_LABEL = "USD (token-pricing estimate)"
CACHEABLE_TOOLS = frozenset({"search_kb", "get_ticket"})

CREATE_ARGS = {
    "user_email": "alice@example.com",
    "category": "access",
    "priority": "high",
    "summary": "Cannot access VPN",
}


def build_workload() -> list[UserTurn]:
    """Return a representative workload with repeated reads and gated writes."""
    return [
        UserTurn(
            "Find the password MFA rotation policy",
            tool="search_kb",
            arguments={"query": "password MFA rotation", "top_k": 2},
        ),
        UserTurn(
            "Repeat the password MFA rotation lookup",
            tool="search_kb",
            arguments={"query": "password MFA rotation", "top_k": 2},
        ),
        UserTurn("Look up TKT-101", tool="get_ticket", arguments={"ticket_id": "TKT-101"}),
        UserTurn(
            "Repeat the TKT-101 lookup", tool="get_ticket", arguments={"ticket_id": "TKT-101"}
        ),
        UserTurn(
            "Request VPN access without approval",
            tool="create_ticket",
            arguments={**CREATE_ARGS, "approved": False},
        ),
        UserTurn(
            "Request VPN access with approval",
            tool="create_ticket",
            arguments={**CREATE_ARGS, "approved": True},
        ),
        UserTurn(
            "Read the newly created ticket",
            tool="get_ticket",
            arguments={"ticket_id": "TKT-1000"},
        ),
        UserTurn(
            "Repeat the new ticket lookup",
            tool="get_ticket",
            arguments={"ticket_id": "TKT-1000"},
        ),
    ]


def build_settings(mode: str) -> Settings:
    """Load settings for ``offline`` or ``live`` without exposing credentials."""
    if mode not in {"offline", "live"}:
        raise ValueError("mode must be 'offline' or 'live'")
    settings = Settings()
    if mode == "offline":
        settings = settings.model_copy(
            update={
                "llm_api_key": SecretStr(""),
                "langfuse_public_key": SecretStr(""),
                "langfuse_secret_key": SecretStr(""),
                "tracing_enabled": False,
            }
        )
    elif not settings.has_llm_api_key:
        raise ValueError("live mode requires LLM_API_KEY in .env")
    if not settings.mcp_auth_token.get_secret_value():
        settings = settings.model_copy(
            update={"mcp_auth_token": SecretStr(secrets.token_urlsafe(16))}
        )
    return settings


def variant_settings(settings: Settings, variant: str) -> Settings:
    """Return the configuration for one benchmark variant."""
    if variant == "baseline":
        return settings.model_copy(
            update={
                "cache_enabled": False,
                "router_model_cheap": settings.router_model_strong,
            }
        )
    if variant == "optimized":
        return settings.model_copy(update={"cache_enabled": True})
    raise ValueError("variant must be 'baseline' or 'optimized'")


def p95_latency_ms(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile (deterministic for small samples)."""
    if not values:
        return 0.0
    ordered = sorted(max(0.0, float(value)) for value in values)
    rank = max(1, math.ceil(0.95 * len(ordered)))
    return round(ordered[rank - 1], 3)


@dataclass(frozen=True, slots=True)
class VariantMetrics:
    """Aggregated metrics for one benchmark variant."""

    success_rate: float
    cost_per_task_usd: float
    p95_latency_ms: float
    cache_hit_rate: float
    model_mix: dict[str, int]
    total_tasks: int
    cache_hits: int

    def as_dict(self) -> dict[str, Any]:
        """Machine-readable representation for the JSON report."""
        return {
            "success_rate": self.success_rate,
            "cost_per_task_usd": self.cost_per_task_usd,
            "p95_latency_ms": self.p95_latency_ms,
            "cache_hit_rate": self.cache_hit_rate,
            "model_mix": dict(self.model_mix),
            "total_tasks": self.total_tasks,
            "cache_hits": self.cache_hits,
        }


def summarize(
    responses: Sequence[AgentResponse], workload: Sequence[UserTurn]
) -> VariantMetrics:
    """Score one variant's responses against the workload."""
    if responses:
        successes = sum(
            1
            for response, turn in zip(responses, workload, strict=False)
            if response.ok
            and response.answer
            and (turn.tool is None or response.tool_name == turn.tool)
        )
        success_rate = round(100.0 * successes / len(responses), 1)
        cost = round(sum(response.cost_usd for response in responses) / len(responses), 6)
    else:
        success_rate = 0.0
        cost = 0.0

    cacheable = sum(1 for turn in workload if turn.tool in CACHEABLE_TOOLS)
    hits = sum(1 for response in responses if response.cache_hit)
    hit_rate = round(100.0 * hits / cacheable, 1) if cacheable else 0.0

    mix: dict[str, int] = {}
    for response in responses:
        mix[response.model_name] = mix.get(response.model_name, 0) + 1

    return VariantMetrics(
        success_rate=success_rate,
        cost_per_task_usd=cost,
        p95_latency_ms=p95_latency_ms([response.latency_ms for response in responses]),
        cache_hit_rate=hit_rate,
        model_mix=dict(sorted(mix.items())),
        total_tasks=len(responses),
        cache_hits=hits,
    )


async def run_variant(
    settings: Settings, variant: str, workload: Sequence[UserTurn]
) -> VariantMetrics:
    """Run the workload through a fresh connected agent for one variant."""
    async with ClientAgent(settings=variant_settings(settings, variant)) as agent:
        responses = await agent.conversation(workload)
    return summarize(responses, workload)


def build_summary(
    mode: str,
    baseline: VariantMetrics,
    optimized: VariantMetrics,
    *,
    workload_size: int,
) -> dict[str, Any]:
    """Build the comparison document written to ``reports/``."""
    return {
        "mode": mode,
        "cost_label": COST_OFFLINE_LABEL if mode == "offline" else COST_LIVE_LABEL,
        "workload_size": workload_size,
        "variants": {
            "baseline": baseline.as_dict(),
            "optimized": optimized.as_dict(),
        },
        "deltas": {
            "cost_per_task_usd": round(
                optimized.cost_per_task_usd - baseline.cost_per_task_usd, 6
            ),
            "p95_latency_ms": round(optimized.p95_latency_ms - baseline.p95_latency_ms, 3),
            "cache_hit_rate": round(optimized.cache_hit_rate - baseline.cache_hit_rate, 1),
        },
    }


def _format_cost(value: float, mode: str) -> str:
    return COST_OFFLINE_LABEL if mode == "offline" else f"${value:.6f}"


def _format_mix(mix: dict[str, int]) -> str:
    return ", ".join(f"{name}:{count}" for name, count in sorted(mix.items())) or "-"


def format_table(summary: dict[str, Any]) -> str:
    """Render a compact baseline-vs-optimized comparison table."""
    baseline = summary["variants"]["baseline"]
    optimized = summary["variants"]["optimized"]
    mode = summary["mode"]
    rows = [
        (
            "Metric",
            "Baseline",
            "Optimized",
        ),
        (
            "success_rate",
            f"{baseline['success_rate']:.1f}%",
            f"{optimized['success_rate']:.1f}%",
        ),
        (
            "cost_per_task_usd",
            _format_cost(baseline["cost_per_task_usd"], mode),
            _format_cost(optimized["cost_per_task_usd"], mode),
        ),
        (
            "p95_latency_ms",
            f"{baseline['p95_latency_ms']:.3f}",
            f"{optimized['p95_latency_ms']:.3f}",
        ),
        (
            "cache_hit_rate",
            f"{baseline['cache_hit_rate']:.1f}%",
            f"{optimized['cache_hit_rate']:.1f}%",
        ),
        (
            "model_mix",
            _format_mix(baseline["model_mix"]),
            _format_mix(optimized["model_mix"]),
        ),
    ]
    widths = [max(len(str(row[index])) for row in rows) for index in range(3)]
    header, *body = rows
    lines = [
        f"Benchmark mode: {mode} ({summary['cost_label']})",
        f"Workload: {summary['workload_size']} tasks",
        "",
        f"| {header[0]:<{widths[0]}} | {header[1]:<{widths[1]}} | "
        f"{header[2]:<{widths[2]}} |",
        f"| {'-' * widths[0]} | {'-' * widths[1]} | {'-' * widths[2]} |",
    ]
    lines.extend(
        f"| {name:<{widths[0]}} | {base:<{widths[1]}} | {opt:<{widths[2]}} |"
        for name, base, opt in body
    )
    return "\n".join(lines)


async def run_benchmark(
    mode: str = "offline",
    output: str | Path | None = None,
    workload: Sequence[UserTurn] | None = None,
) -> dict[str, Any]:
    """Run both variants, write the JSON summary, and return it."""
    settings = build_settings(mode)
    tasks = list(workload) if workload is not None else build_workload()
    baseline = await run_variant(settings, "baseline", tasks)
    optimized = await run_variant(settings, "optimized", tasks)
    summary = build_summary(mode, baseline, optimized, workload_size=len(tasks))

    destination = Path(output) if output is not None else DEFAULT_OUTPUT
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``python -m helpdesk_mcp.benchmark``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--offline", action="store_true", help="deterministic mock mode (default)"
    )
    group.add_argument("--live", action="store_true", help="use .env Groq + Langfuse keys")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    mode = "live" if args.live else "offline"
    try:
        summary = asyncio.run(run_benchmark(mode=mode, output=args.output))
    except ValueError as exc:
        print(f"Benchmark failed: {exc}", file=sys.stderr)
        return 2

    print(format_table(summary))
    print(f"\nWrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
