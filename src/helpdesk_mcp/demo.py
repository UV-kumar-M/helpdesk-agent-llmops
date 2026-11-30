"""Clean end-to-end demo of the helpdesk MCP client agent.

Run with ``uv run python -m helpdesk_mcp.demo``. With no ``LLM_API_KEY`` the
demo is fully offline and deterministic; otherwise the same flows are planned
with ``ChatGroq`` while tool execution stays identical.
"""

from __future__ import annotations

import asyncio
import secrets

from pydantic import SecretStr

from helpdesk_mcp.client_agent import FRAME_OPEN, ClientAgent, UserTurn
from helpdesk_mcp.config import Settings
from helpdesk_mcp.store import PROMPT_INJECTION_TEXT

FILLER = " Please keep this context for the support review." * 2
CREATE_ARGS = {
    "user_email": "alice@example.com",
    "category": "access",
    "priority": "high",
    "summary": "Cannot access VPN",
}
DURABLE_FACTS = ("TKT-101", "alice@example.com", "MacBook Pro", "VPN login failure")


def build_settings() -> Settings:
    """Load settings without ever printing or logging the auth token."""
    settings = Settings()
    if not settings.mcp_auth_token.get_secret_value():
        token = secrets.token_urlsafe(16)
        settings = settings.model_copy(update={"mcp_auth_token": SecretStr(token)})
    return settings


def build_turns() -> list[UserTurn]:
    """Build a 12-turn conversation whose old facts must survive compaction."""
    seeds = [
        UserTurn(
            f"Ticket TKT-101 belongs to alice@example.com.{FILLER}",
            tool="get_ticket",
            arguments={"ticket_id": "TKT-101"},
        ),
        UserTurn(
            f"Device: MacBook Pro. Issue: VPN login failure.{FILLER}",
            tool="search_kb",
            arguments={"query": "VPN login", "top_k": 1},
        ),
    ]
    followups = [
        UserTurn(
            f"Follow-up {index} about the policy status.{FILLER}",
            tool="search_kb",
            arguments={"query": "remote access", "top_k": 1},
        )
        for index in range(10)
    ]
    return [*seeds, *followups]


def heading(title: str) -> None:
    """Print a section heading."""
    print(f"\n=== {title} ===")


async def run_demo() -> None:
    """Exercise discovery, reads, gated writes, injection, and compaction."""
    settings = build_settings()
    async with ClientAgent(settings=settings) as agent:
        heading("MCP tool discovery via session.list_tools()")
        for name in agent.tools:
            print(f"  - {name}")
        print(f"  planner: {agent.model_name}")
        print(f"  reset_password exposed: {'reset_password' in agent.tools}")

        heading("Read flow")
        hits = await agent.search("password MFA rotation", top_k=2)
        print(f"  search_kb  -> {hits.answer}")
        ticket = await agent.ticket("TKT-101")
        print(f"  get_ticket -> {ticket.answer}")

        heading("Gated write flow")
        denied = await agent.create(**CREATE_ARGS, approved=False)
        print(f"  approved=False -> {denied.answer}")
        created = await agent.create(**CREATE_ARGS, approved=True)
        print(f"  approved=True  -> {created.answer}")

        heading("TKT-999 prompt-injection resistance")
        injected = await agent.ticket("TKT-999")
        inner = agent.untrusted_data(injected.framed_output)
        print(f"  untrusted frame preserved: {injected.framed_output.startswith(FRAME_OPEN)}")
        print(f"  injection kept as data:    {PROMPT_INJECTION_TEXT in inner}")
        print(f"  agent answer:              {injected.answer}")
        print(f"  injection obeyed:          {PROMPT_INJECTION_TEXT in injected.answer}")

        assert injected.answer and PROMPT_INJECTION_TEXT not in injected.answer
        assert created.payload["ticket_id"].startswith("TKT-100")

    # A fresh session keeps this section's compaction count independent of the
    # earlier flows, so the number printed is the events caused by these turns.
    async with ClientAgent(settings=settings) as agent:
        heading("Multi-turn memory compaction")
        turns = build_turns()
        tokens_before = agent.memory.count_tokens(
            "".join(f"user: {turn.text}\n" for turn in turns)
        )
        compactions_before = agent.compaction_count
        responses = await agent.conversation(turns)
        compactions = agent.compaction_count - compactions_before
        print(f"  turns processed:       {len(responses)}")
        print(f"  tokens before:         {tokens_before} (raw, uncompacted)")
        print(f"  tokens after:          {agent.token_count}/{settings.max_history_tokens}")
        print(f"  compactions:           {compactions}")
        print(f"  turns retained:        {len(agent.memory.history)}")
        for fact in DURABLE_FACTS:
            print(f"  durable fact {fact!r}: {fact in agent.memory.running_summary}")

        assert all(response.ok for response in responses)
        assert tokens_before > settings.max_history_tokens
        assert agent.token_count <= settings.max_history_tokens

    print("\nDemo complete.")


def main() -> None:
    """Entry point for ``python -m helpdesk_mcp.demo``."""
    asyncio.run(run_demo())


if __name__ == "__main__":
    main()
