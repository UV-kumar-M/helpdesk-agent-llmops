"""Authenticated FastMCP stdio server for policy search and helpdesk tickets.

stdout is reserved for JSON-RPC traffic. Diagnostics use the standard library
logger (which writes to stderr); this module never prints to stdout.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from helpdesk_mcp.config import Settings
from helpdesk_mcp.kb import PolicyKB
from helpdesk_mcp.models import CreateTicketInput, GetTicketInput, SearchKbInput
from helpdesk_mcp.security import verify_approval, verify_auth_token
from helpdesk_mcp.store import HelpdeskStore, wrap_tool_output

try:  # MCP SDK 1.x
    from mcp.server.fastmcp import FastMCP
except ModuleNotFoundError:  # MCP SDK 2.x renamed FastMCP to MCPServer
    from mcp.server.mcpserver import MCPServer as FastMCP

logger = logging.getLogger(__name__)

RESOURCE_URI = "helpdesk://policy-summary"


def create_server(
    settings: Settings | None = None,
    *,
    kb: PolicyKB | None = None,
    store: HelpdeskStore | None = None,
) -> FastMCP:
    """Build a server with injectable settings, KB, and store.

    Injecting dependencies keeps tests deterministic: each in-process server
    gets its own ticket store and keyword-only KB, while the module-level
    server used by stdio uses the configured Chroma-backed KB.
    """
    settings = settings or Settings()
    kb = kb or PolicyKB(settings.policy_docs_dir)
    store = store or HelpdeskStore()
    server = FastMCP("helpdesk-mcp")

    @server.tool()
    def search_kb(
        query: str, top_k: int = 3, auth_token: str = ""
    ) -> list[dict[str, Any]]:
        """Search local policy documents for the given query."""
        verify_auth_token(auth_token, settings)
        args = SearchKbInput(query=query, top_k=top_k, auth_token=auth_token)
        return [dict(hit) for hit in kb.search(args.query, args.top_k)]

    @server.tool()
    def get_ticket(ticket_id: str, auth_token: str = "") -> str:
        """Look up a ticket and frame its untrusted payload as data."""
        verify_auth_token(auth_token, settings)
        args = GetTicketInput(ticket_id=ticket_id, auth_token=auth_token)
        ticket = store.get_ticket(args.ticket_id)
        return wrap_tool_output(json.dumps(ticket, sort_keys=True))

    @server.tool()
    def create_ticket(
        user_email: str,
        category: str,
        priority: str,
        summary: str,
        approved: bool = False,
        auth_token: str = "",
    ) -> dict[str, Any]:
        """Create a ticket only after explicit approval (gated write)."""
        verify_auth_token(auth_token, settings)
        args = CreateTicketInput(
            user_email=user_email,
            category=category,
            priority=priority,
            summary=summary,
            approved=approved,
            auth_token=auth_token,
        )
        if not args.approved:
            return {"status": "denied", "reason": "approval_required", "ticket_id": None}

        verify_approval(args.approved)
        ticket = store.create_ticket(
            user_email=args.user_email,
            category=args.category,
            priority=args.priority,
            summary=args.summary,
        )
        return {
            "status": "created",
            "ticket_id": ticket["ticket_id"],
            "ticket": ticket,
        }

    @server.resource(RESOURCE_URI, name="policy-summary", mime_type="text/plain")
    def policy_summary() -> str:
        """Read-only overview of policy topics and retrieval mode."""
        lines = [
            "helpdesk policy summary",
            f"retrieval_mode: {kb.retrieval_mode}",
            "topics:",
        ]
        topics = kb.list_topics()
        lines.extend(f"- {topic}" for topic in topics)
        if not topics:
            lines.append("- (none)")
        return "\n".join(lines) + "\n"

    return server


mcp = create_server()


def main() -> None:
    """Run the stdio transport; all protocol traffic stays on stdout."""
    logger.debug("Starting helpdesk-mcp stdio server")
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
