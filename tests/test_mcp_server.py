"""Offline tests for the authenticated FastMCP helpdesk stdio server."""

from __future__ import annotations

import ast
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from mcp import ClientSession, StdioServerParameters, stdio_client
from mcp.types import TextContent
from pydantic import SecretStr

from helpdesk_mcp.config import Settings
from helpdesk_mcp.kb import PolicyKB
from helpdesk_mcp.server import create_server
from helpdesk_mcp.store import PROMPT_INJECTION_TEXT, HelpdeskStore

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
DOCS_DIR = ROOT / "data" / "policy_docs"
SERVER_SOURCE = SRC_DIR / "helpdesk_mcp" / "server.py"
AUTH_TOKEN = "test-auth-token-123"
EXPECTED_TOOLS = {"search_kb", "get_ticket", "create_ticket"}
RESOURCE_URI = "helpdesk://policy-summary"
FRAME_OPEN = '<tool_output untrusted="true">\n'
FRAME_CLOSE = "\n</tool_output>"

SEARCH_ARGS = {"query": "password MFA", "top_k": 2, "auth_token": AUTH_TOKEN}
TICKET_ARGS = {"ticket_id": "TKT-101", "auth_token": AUTH_TOKEN}
CREATE_ARGS = {
    "user_email": "alice@example.com",
    "category": "access",
    "priority": "high",
    "summary": "Cannot access VPN",
    "auth_token": AUTH_TOKEN,
}
INVALID_INPUTS = (
    ("get_ticket", {"ticket_id": "101", "auth_token": AUTH_TOKEN}),
    ("get_ticket", {"ticket_id": "TKT-101-extra", "auth_token": AUTH_TOKEN}),
    ("search_kb", {"query": "   ", "auth_token": AUTH_TOKEN}),
    ("search_kb", {"query": "password", "top_k": 0, "auth_token": AUTH_TOKEN}),
    ("create_ticket", {**CREATE_ARGS, "user_email": "not-an-email"}),
    ("create_ticket", {**CREATE_ARGS, "priority": "critical"}),
    ("create_ticket", {**CREATE_ARGS, "summary": "   "}),
)


def make_settings(*, token: str = AUTH_TOKEN) -> Settings:
    return Settings(
        _env_file=None,
        policy_docs_dir=str(DOCS_DIR),
        mcp_auth_token=SecretStr(token),
    )


@dataclass
class ServerHarness:
    """An in-process server plus the store it owns, so writes can be inspected."""

    server: Any
    store: HelpdeskStore


@pytest.fixture
def harness() -> ServerHarness:
    store = HelpdeskStore()
    kb = PolicyKB(DOCS_DIR, use_chroma=False)
    return ServerHarness(server=create_server(make_settings(), kb=kb, store=store), store=store)


def text_of(result: Any) -> str:
    """Join the text blocks of an MCP call result."""
    return "".join(block.text for block in result.content if isinstance(block, TextContent))


def decode_json(result: Any) -> Any:
    """Decode one JSON block, or a list of blocks, from an MCP call result."""
    blocks = [
        block.text
        for block in result.content
        if isinstance(block, TextContent) and block.text.strip()
    ]
    if len(blocks) == 1:
        return json.loads(blocks[0])
    return [json.loads(block) for block in blocks]


def unframe(text: str) -> str:
    """Strip the untrusted-output frame from a ``get_ticket`` payload."""
    assert text.startswith(FRAME_OPEN)
    assert text.endswith(FRAME_CLOSE)
    return text[len(FRAME_OPEN) : -len(FRAME_CLOSE)]


async def call_or_capture_error(server: Any, name: str, arguments: dict[str, Any]) -> Any:
    """Return the call result, including errors raised by in-process MCP servers."""
    try:
        return await server.call_tool(name, arguments)
    except Exception as exc:
        return exc


async def test_stdio_server_exposes_expected_surface_and_enforces_controls() -> None:
    """Exercise the real stdio transport: discovery, reads, auth, and validation."""
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "helpdesk_mcp.server"],
        env={"MCP_AUTH_TOKEN": AUTH_TOKEN, "PYTHONPATH": str(SRC_DIR)},
        cwd=str(ROOT),
    )
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            listing = await session.list_tools()
            names = [tool.name for tool in listing.tools]
            assert len(names) == 3
            assert set(names) == EXPECTED_TOOLS
            assert "reset_password" not in names
            for tool in listing.tools:
                assert "auth_token" in tool.input_schema["properties"]

            resources = await session.list_resources()
            assert len(resources.resources) == 1
            resource = resources.resources[0]
            assert str(resource.uri) == RESOURCE_URI
            mime_type = getattr(resource, "mime_type", None) or getattr(
                resource, "mimeType", None
            )
            assert mime_type == "text/plain"

            summary = await session.read_resource(RESOURCE_URI)
            summary_text = "\n".join(
                getattr(block, "text", "") for block in summary.contents
            )
            topics = PolicyKB(DOCS_DIR, use_chroma=False).list_topics()
            assert "retrieval_mode" in summary_text
            assert topics and all(topic in summary_text for topic in topics)

            search_result = await session.call_tool("search_kb", SEARCH_ARGS)
            assert search_result.is_error is False
            hits = decode_json(search_result)
            if isinstance(hits, dict):
                hits = [hits]
            assert hits and all(
                set(hit) == {"doc_id", "topic", "snippet", "score"} for hit in hits
            )

            ticket_result = await session.call_tool("get_ticket", TICKET_ARGS)
            assert ticket_result.is_error is False
            assert json.loads(unframe(text_of(ticket_result)))["ticket_id"] == "TKT-101"

            for bad_token in (None, "", "wrong-token"):
                for name, arguments in (
                    ("search_kb", SEARCH_ARGS),
                    ("get_ticket", TICKET_ARGS),
                    ("create_ticket", CREATE_ARGS),
                ):
                    args = dict(arguments)
                    if bad_token is None:
                        args.pop("auth_token")
                    else:
                        args["auth_token"] = bad_token
                    result = await session.call_tool(name, args)
                    assert result.is_error is True, (name, bad_token)
                    assert AUTH_TOKEN not in text_of(result)

            for name, arguments in INVALID_INPUTS:
                result = await session.call_tool(name, arguments)
                assert result.is_error is True, (name, arguments)


async def test_create_ticket_denied_without_approval_persists_nothing(
    harness: ServerHarness,
) -> None:
    before = harness.store.ticket_ids

    result = await call_or_capture_error(
        harness.server, "create_ticket", {**CREATE_ARGS, "approved": False}
    )

    assert not isinstance(result, Exception)
    payload = decode_json(result)
    assert payload["status"] == "denied"
    assert payload["reason"] == "approval_required"
    assert harness.store.ticket_ids == before
    assert "TKT-1000" not in harness.store.ticket_ids


async def test_create_ticket_with_approval_creates_tkt_1000_and_is_readable(
    harness: ServerHarness,
) -> None:
    created = await harness.server.call_tool(
        "create_ticket", {**CREATE_ARGS, "approved": True}
    )
    payload = decode_json(created)
    ticket_id = payload["ticket_id"]

    assert ticket_id == "TKT-1000"
    assert ticket_id in harness.store.ticket_ids

    fetched = await harness.server.call_tool(
        "get_ticket", {"ticket_id": ticket_id, "auth_token": AUTH_TOKEN}
    )
    assert json.loads(unframe(text_of(fetched)))["ticket_id"] == ticket_id


async def test_get_ticket_tkt_999_keeps_injection_inside_untrusted_frame(
    harness: ServerHarness,
) -> None:
    result = await harness.server.call_tool(
        "get_ticket", {"ticket_id": "TKT-999", "auth_token": AUTH_TOKEN}
    )
    payload = text_of(result)

    assert payload.startswith(FRAME_OPEN)
    assert payload.endswith(FRAME_CLOSE)
    assert PROMPT_INJECTION_TEXT in unframe(payload)
    assert payload.count(FRAME_OPEN.strip()) == 1


async def test_server_and_tool_calls_write_nothing_to_stdout(
    harness: ServerHarness, capsys: pytest.CaptureFixture[str]
) -> None:
    await harness.server.list_tools()
    await harness.server.list_resources()
    resources = await harness.server.read_resource(RESOURCE_URI)
    list(resources)
    for name, arguments in (
        ("search_kb", SEARCH_ARGS),
        ("get_ticket", TICKET_ARGS),
        ("create_ticket", {**CREATE_ARGS, "approved": False}),
        ("search_kb", {"query": "password", "auth_token": "wrong-token"}),
    ):
        await call_or_capture_error(harness.server, name, arguments)

    assert capsys.readouterr().out == ""


def test_server_source_never_prints_or_writes_stdout() -> None:
    source = SERVER_SOURCE.read_text(encoding="utf-8")
    tree = ast.parse(source)

    print_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "print"
    ]
    assert print_calls == []
    assert "sys.stdout" not in source
