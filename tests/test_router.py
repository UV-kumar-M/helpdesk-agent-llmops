"""Offline, deterministic tests for task routing and cost estimation."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import SecretStr

from helpdesk_mcp.config import Settings
from helpdesk_mcp.router import (
    MODEL_PRICING_PER_1M,
    OFFLINE_MODEL,
    estimate_cost_usd,
    route_task,
)


def make_settings(**overrides: Any) -> Settings:
    """Build settings isolated from any local ``.env`` file."""
    return Settings(_env_file=None, **overrides)


@pytest.mark.parametrize("tools", [("search_kb",), ("get_ticket",), ("create_ticket",)])
@pytest.mark.parametrize("expected_steps,has_write", [(1, False), (3, True)])
def test_offline_mode_always_uses_mock(
    tools: tuple[str, ...], expected_steps: int, has_write: bool
) -> None:
    settings = make_settings()
    assert route_task(tools, expected_steps, has_write, settings) == OFFLINE_MODEL


@pytest.mark.parametrize("tools", [("search_kb",), ("get_ticket",), ("search_kb", "get_ticket")])
def test_single_read_only_task_uses_cheap_model(tools: tuple[str, ...]) -> None:
    settings = make_settings(llm_api_key=SecretStr("test-key"))
    assert route_task(tools, settings=settings) == settings.router_model_cheap


@pytest.mark.parametrize(
    "tools,expected_steps,has_write",
    [
        (("create_ticket",), 1, False),
        (("search_kb",), 1, True),
        (("search_kb", "get_ticket"), 2, False),
        ((), 1, True),
    ],
)
def test_writes_and_multistep_tasks_use_strong_model(
    tools: tuple[str, ...], expected_steps: int, has_write: bool
) -> None:
    settings = make_settings(llm_api_key=SecretStr("test-key"))
    assert (
        route_task(tools, expected_steps, has_write, settings) == settings.router_model_strong
    )


def test_router_honors_custom_model_names() -> None:
    settings = make_settings(
        llm_api_key=SecretStr("test-key"),
        router_model_cheap="cheap-custom",
        router_model_strong="strong-custom",
    )
    assert route_task(("search_kb",), settings=settings) == "cheap-custom"
    assert route_task(("create_ticket",), settings=settings) == "strong-custom"


def test_offline_cost_is_always_zero() -> None:
    assert estimate_cost_usd(OFFLINE_MODEL, 10_000, 10_000) == 0.0


def test_cost_uses_per_1m_input_and_output_prices() -> None:
    model = "openai/gpt-oss-120b"
    pricing = MODEL_PRICING_PER_1M[model]
    expected = (1_000_000 * pricing["input"] + 2_000_000 * pricing["output"]) / 1_000_000
    assert estimate_cost_usd(model, 1_000_000, 2_000_000) == pytest.approx(expected)


def test_unknown_model_and_negative_tokens_are_safe() -> None:
    assert estimate_cost_usd("not-priced", 100, 100) == 0.0
    assert estimate_cost_usd("openai/gpt-oss-20b", -10, -20) == 0.0
