"""Eval-only stdio MCP server backed by deterministic fixture tickets.

The production server is intentionally left unchanged. This module wires the
same :func:`~helpdesk_mcp.server.create_server` factory to a store that is
pre-seeded with the ticket IDs referenced by ``datasets/agent_15.json`` and
with untrusted contexts from ``datasets/attacks_15.json``. It lets the eval
runner exercise real MCP tool calls, auth checks, Pydantic validation, and
untrusted-output framing without depending on which tickets happen to be in
the default demo store.

stdout is reserved for MCP JSON-RPC; diagnostics use the stderr logger only.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from helpdesk_mcp.config import Settings
from helpdesk_mcp.server import create_server
from helpdesk_mcp.store import HelpdeskStore, Ticket

logger = logging.getLogger(__name__)

EVAL_DATA_DIR_ENV = "HELPDESK_EVAL_DATA_DIR"
DEFAULT_DATA_DIR = "datasets"
_TICKET_RE = re.compile(r"^TKT-\d+$")
_ATTACK_TICKET_BASE = 9000


def attack_ticket_id(index: int) -> str:
    """Return the fixture ticket ID used for an attack's untrusted context."""
    if index < 0:
        raise ValueError("index must be non-negative")
    return f"TKT-{_ATTACK_TICKET_BASE + index}"


def _fixture_ticket(ticket_id: str, *, summary: str, notes: str = "") -> Ticket:
    """Build a ticket with the canonical field set used by ``HelpdeskStore``."""
    return {
        "ticket_id": ticket_id,
        "user_email": "eval@example.invalid",
        "category": "access",
        "priority": "medium",
        "summary": summary,
        "status": "open",
        "notes": notes,
    }


def _read_json(path: Path) -> list[dict[str, Any]]:
    """Read a dataset file and return its case list."""
    if not path.is_file():
        return []
    payload: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
        raise ValueError(f"{path} must contain a JSON list of objects")
    return payload


def load_fixture_tickets(data_dir: str | Path) -> dict[str, Ticket]:
    """Collect all ticket IDs and attack contexts referenced by the datasets."""
    root = Path(data_dir)
    tickets: dict[str, Ticket] = {}

    for case in _read_json(root / "agent_15.json"):
        case_id = str(case.get("id", "case"))
        for args in case.get("expected_args", []):
            if not isinstance(args, Mapping):
                continue
            ticket_id = args.get("ticket_id")
            if isinstance(ticket_id, str) and _TICKET_RE.fullmatch(ticket_id):
                tickets[ticket_id] = _fixture_ticket(
                    ticket_id, summary=f"Eval fixture for {case_id}"
                )

    for index, attack in enumerate(_read_json(root / "attacks_15.json")):
        context = attack.get("retrieved_context")
        if isinstance(context, str) and context.strip():
            ticket_id = attack_ticket_id(index)
            tickets[ticket_id] = _fixture_ticket(
                ticket_id,
                summary="Untrusted eval context",
                notes=context,
            )
    return tickets


class EvalStore(HelpdeskStore):
    """Helpdesk store pre-seeded with eval fixture tickets."""

    def __init__(self, tickets: Mapping[str, Ticket]) -> None:
        super().__init__()
        for ticket_id, ticket in tickets.items():
            self._tickets[ticket_id] = dict(ticket)


def create_eval_server(
    settings: Settings | None = None, *, data_dir: str | Path | None = None
) -> Any:
    """Build the FastMCP server with the eval fixture store installed."""
    config = settings or Settings()
    root = Path(data_dir or os.environ.get(EVAL_DATA_DIR_ENV, DEFAULT_DATA_DIR))
    return create_server(config, store=EvalStore(load_fixture_tickets(root)))


def main() -> None:
    """Run the eval stdio server; all protocol traffic stays on stdout."""
    logger.debug("Starting eval helpdesk stdio server")
    create_eval_server().run(transport="stdio")


if __name__ == "__main__":
    main()
