"""Deterministic model routing and USD cost estimation for agent turns.

Routing never contacts a network: it only inspects the requested tool sequence
and the configured model names. Without an ``LLM_API_KEY`` every task is served
by the ``offline-mock`` planner, so its estimated cost is always zero.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TypedDict

from helpdesk_mcp.config import Settings

OFFLINE_MODEL = "offline-mock"
READ_ONLY_TOOLS = frozenset({"search_kb", "get_ticket"})
WRITE_TOOLS = frozenset({"create_ticket"})


class ModelPricing(TypedDict):
    """USD price per 1M tokens for a model's input and output streams."""

    input: float
    output: float


# Illustrative Groq-style prices in USD per 1M tokens. Update when provider
# pricing changes; unknown models deliberately estimate zero rather than guess.
MODEL_PRICING_PER_1M: dict[str, ModelPricing] = {
    OFFLINE_MODEL: {"input": 0.0, "output": 0.0},
    "openai/gpt-oss-20b": {"input": 0.05, "output": 0.20},
    "openai/gpt-oss-120b": {"input": 0.15, "output": 0.60},
    "llama-3.1-8b-instant": {"input": 0.05, "output": 0.08},
    "llama-3.3-70b-versatile": {"input": 0.59, "output": 0.79},
}


def route_task(
    tools: Sequence[str],
    expected_steps: int = 1,
    has_write: bool = False,
    settings: Settings | None = None,
) -> str:
    """Select the model for one task.

    Offline mode always wins. A write, an explicit ``create_ticket`` in the
    planned tools, or a multi-step task needs the strong model; otherwise a
    single read-only task uses the cheap model.
    """
    config = settings or Settings()
    if not config.has_llm_api_key:
        return OFFLINE_MODEL

    names = frozenset(tools)
    if has_write or expected_steps > 1 or bool(WRITE_TOOLS & names):
        return config.router_model_strong
    return config.router_model_cheap


def estimate_cost_usd(model: str, tokens_in: int, tokens_out: int) -> float:
    """Estimate the USD cost of a turn from its model and token counts."""
    if model == OFFLINE_MODEL:
        return 0.0
    pricing: Mapping[str, float] | None = MODEL_PRICING_PER_1M.get(model)
    if pricing is None:
        return 0.0
    inp = max(0, tokens_in)
    out = max(0, tokens_out)
    return round((inp * pricing["input"] + out * pricing["output"]) / 1_000_000, 9)


__all__ = [
    "MODEL_PRICING_PER_1M",
    "OFFLINE_MODEL",
    "READ_ONLY_TOOLS",
    "WRITE_TOOLS",
    "ModelPricing",
    "estimate_cost_usd",
    "route_task",
]
