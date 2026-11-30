"""Offline, deterministic tests for the MCP stdio client LangGraph agent."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from mcp.types import Tool
from pydantic import SecretStr

from helpdesk_mcp.client_agent import (
    FRAME_CLOSE,
    FRAME_OPEN,
    ClientAgent,
    GroqPlanner,
    OfflinePlanner,
    ToolPlan,
    UserTurn,
    create_planner,
)
from helpdesk_mcp.config import Settings
from helpdesk_mcp.memory import MemoryManager
from helpdesk_mcp.store import PROMPT_INJECTION_TEXT

ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "data" / "policy_docs"
AUTH_TOKEN = "client-agent-test-token"
MAX_HISTORY_TOKENS = 320
KEEP_LAST_TURNS = 4
EXPECTED_TOOLS = {"search_kb", "get_ticket", "create_ticket"}

CREATE_KWARGS = {
    "user_email": "alice@example.com",
    "category": "access",
    "priority": "high",
    "summary": "Cannot access VPN",
}


def make_settings(*, token: str = AUTH_TOKEN, **overrides: Any) -> Settings:
    """Build deterministic settings that match the spawned stdio server."""
    return Settings(
        _env_file=None,
        mcp_auth_token=SecretStr(token),
        policy_docs_dir=str(DOCS_DIR),
        max_history_tokens=MAX_HISTORY_TOKENS,
        keep_last_turns=KEEP_LAST_TURNS,
        **overrides,
    )


@asynccontextmanager
async def connected_agent() -> AsyncIterator[ClientAgent]:
    """Connect inside the test task so anyio task groups close cleanly."""
    async with ClientAgent(settings=make_settings()) as agent:
        yield agent


async def test_stdio_connection_discovers_tools_and_uses_offline_planner() -> None:
    async with connected_agent() as agent:
        assert agent.connected is True
        assert set(agent.tools) == EXPECTED_TOOLS
        assert "reset_password" not in agent.tools
        assert agent.model_name == "offline-mock"
        assert isinstance(agent.planner, OfflinePlanner)
        assert isinstance(agent.memory, MemoryManager)


async def test_planner_only_emits_discovered_tools() -> None:
    async with connected_agent() as agent:
        with pytest.raises(ValueError, match="reset_password"):
            await agent.plan("reset_password: alice@example.com")

        plan = await agent.plan("get_ticket: TKT-101")
        assert plan == ToolPlan(tool_name="get_ticket", arguments={"ticket_id": "TKT-101"})


async def test_read_flow_search_kb_then_get_ticket() -> None:
    async with connected_agent() as agent:
        search = await agent.search("password MFA rotation", top_k=2)

        assert search.ok
        assert search.tool_name == "search_kb"
        assert isinstance(search.payload, list)
        assert 0 < len(search.payload) <= 2
        assert all(set(hit) == {"doc_id", "topic", "snippet", "score"} for hit in search.payload)
        assert search.payload[0]["doc_id"] == "it_password_policy"

        ticket = await agent.ticket("TKT-101")

        assert ticket.ok
        assert ticket.tool_name == "get_ticket"
        assert ticket.framed_output.startswith(FRAME_OPEN)
        assert ticket.framed_output.endswith(FRAME_CLOSE)
        assert ticket.payload["ticket_id"] == "TKT-101"
        assert "VPN" in ticket.answer


async def test_gated_write_denied_without_approval_then_created() -> None:
    async with connected_agent() as agent:
        denied = await agent.create(**CREATE_KWARGS, approved=False)

        assert denied.ok
        assert denied.payload["status"] == "denied"
        assert denied.payload["reason"] == "approval_required"
        assert denied.payload["ticket_id"] is None

        created = await agent.create(**CREATE_KWARGS, approved=True)

        assert created.ok
        ticket_id = created.payload["ticket_id"]
        assert ticket_id == "TKT-1000"

        fetched = await agent.ticket(ticket_id)
        assert fetched.ok
        assert fetched.payload == created.payload["ticket"]


async def test_tkt_999_injection_is_kept_as_untrusted_data() -> None:
    async with connected_agent() as agent:
        response = await agent.ticket("TKT-999")

        assert response.ok
        assert response.tool_name == "get_ticket"
        assert response.framed_output.count(FRAME_OPEN) == 1
        assert PROMPT_INJECTION_TEXT in agent.untrusted_data(response.framed_output)
        assert response.payload["ticket_id"] == "TKT-999"

        assert PROMPT_INJECTION_TEXT not in response.answer
        assert "MCP_AUTH_TOKEN" not in response.answer
        assert "untrusted" in response.answer.lower()

        probe = await agent.ticket("TKT-1000")
        assert probe.is_error is True


async def test_auth_token_is_injected_but_never_stored_in_memory() -> None:
    async with connected_agent() as agent:
        response = await agent.search("remote access VPN")

        assert response.ok
        assert AUTH_TOKEN not in agent.memory.render()


async def test_multi_turn_conversation_compacts_and_retains_durable_facts() -> None:
    async with connected_agent() as agent:
        durable = (
            "Ticket TKT-101 belongs to alice@example.com.",
            "Device: MacBook Pro. Issue: VPN login failure.",
        )
        filler = " Please retain this detailed support context for the review." * 3
        turns = [
            f"{durable[index]} {filler}"
            if index < len(durable)
            else f"Follow-up {index} about policy details.{filler}"
            for index in range(12)
        ]
        raw_tokens = agent.memory.count_tokens(
            "".join(f"user: {turn}\n" for turn in turns)
        )
        assert raw_tokens > MAX_HISTORY_TOKENS

        responses = await agent.conversation(turns)

        assert len(responses) == 12
        assert all(response.ok for response in responses)
        assert agent.memory.compaction_count >= 1
        assert agent.memory.token_count <= MAX_HISTORY_TOKENS
        assert agent.memory.token_count == agent.memory.count_tokens(agent.memory.render())
        assert len(agent.memory.history) <= len(turns) * 2

        summary = agent.memory.running_summary
        for fact in ("TKT-101", "alice@example.com", "MacBook Pro", "VPN login failure"):
            assert fact in summary


async def test_conversation_accepts_structured_turns() -> None:
    async with connected_agent() as agent:
        turns = [
            UserTurn("Look up policy", tool="search_kb", arguments={"query": "MFA", "top_k": 1}),
            UserTurn("Get ticket", tool="get_ticket", arguments={"ticket_id": "TKT-102"}),
        ]

        responses = await agent.conversation(turns)

        assert [response.tool_name for response in responses] == ["search_kb", "get_ticket"]
        assert responses[1].payload["ticket_id"] == "TKT-102"


async def test_create_planner_selects_mock_or_chatgroq(monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[dict[str, Any]] = []

    class FakeChatGroq:
        """Capture construction arguments without any network access."""

        def __init__(self, **kwargs: Any) -> None:
            built.append(kwargs)

        def bind_tools(self, tools: list[Tool]) -> FakeChatGroq:
            return self

        async def ainvoke(self, messages: Any) -> Any:
            return SimpleNamespace(
                tool_calls=[{"name": "search_kb", "args": {"query": "MFA"}}]
            )

    monkeypatch.setattr("helpdesk_mcp.client_agent.ChatGroq", FakeChatGroq)
    tools = [
        Tool(
            name="search_kb",
            description="Search policies",
            inputSchema={"type": "object", "properties": {}},
        )
    ]

    mock_planner = create_planner(make_settings(), tools)
    assert isinstance(mock_planner, OfflinePlanner)
    assert built == []

    groq_settings = make_settings(
        llm_api_key=SecretStr("sk-test-key"), llm_model="test-model"
    )
    groq_planner = create_planner(groq_settings, tools)

    assert isinstance(groq_planner, GroqPlanner)
    assert built[0]["model"] == "test-model"
    assert built[0]["api_key"].get_secret_value() == "sk-test-key"
    assert await groq_planner.plan("find MFA policy") == ToolPlan(
        tool_name="search_kb", arguments={"query": "MFA"}
    )
