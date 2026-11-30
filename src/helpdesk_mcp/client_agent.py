"""LangGraph agent that talks to the FastMCP server over stdio.

The agent never imports server tool functions. It opens a ``stdio_client``
session, discovers the available tools with ``session.list_tools()``, and runs
every tool call through ``session.call_tool()``. Planning uses ``ChatGroq`` when
``LLM_API_KEY`` is configured and a deterministic offline planner otherwise.

Untrusted tool output (notably ``get_ticket``) is preserved verbatim inside its
``<tool_output untrusted="true">`` frame. Answers are built from an allowlist of
ticket fields, so injected instructions inside the frame are treated strictly as
data and never acted upon.
"""

from __future__ import annotations

import json
import logging
import re
import shlex
import sys
import time
from collections.abc import AsyncIterator, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypedDict

from langchain_core.messages import HumanMessage

try:
    import uuid_utils.compat  # noqa: F401
except ImportError:
    import sys
    import types
    import uuid

    _uuid_mod = types.ModuleType("uuid_utils")
    _uuid_compat = types.ModuleType("uuid_utils.compat")
    _uuid_compat.uuid7 = uuid.uuid4
    _uuid_mod.compat = _uuid_compat
    sys.modules.setdefault("uuid_utils", _uuid_mod)
    sys.modules.setdefault("uuid_utils.compat", _uuid_compat)

from langgraph.graph import END, START, StateGraph
from mcp import ClientSession, StdioServerParameters, stdio_client
from mcp.types import TextContent, Tool

from helpdesk_mcp.cache import TTLResponseCache
from helpdesk_mcp.config import Settings
from helpdesk_mcp.memory import MemoryManager
from helpdesk_mcp.router import estimate_cost_usd, route_task
from helpdesk_mcp.tracing import Tracer, get_tracer

logger = logging.getLogger(__name__)

FRAME_OPEN = '<tool_output untrusted="true">'
FRAME_CLOSE = "</tool_output>"
DEFAULT_SERVER_ARGS = ("-m", "helpdesk_mcp.server")

_CATEGORIES = frozenset({"access", "hardware", "network", "hr", "security"})
_PRIORITIES = frozenset({"low", "medium", "high", "urgent"})
_APPROVAL_TOKENS = frozenset({"approved", "--approved", "approve", "yes"})
_EMAIL_RE = re.compile(r"[^\s@]+@[^\s@]+\.[^\s@]+")
_TICKET_RE = re.compile(r"\bTKT-\d+\b")


@dataclass(frozen=True, slots=True)
class ToolPlan:
    """The tool and arguments selected for one agent turn."""

    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class UserTurn:
    """A conversation turn with an optional explicit tool directive."""

    text: str
    tool: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class AgentResponse:
    """The full, auditable result of one agent turn."""

    answer: str
    tool_name: str | None
    arguments: dict[str, Any]
    framed_output: str
    payload: Any
    is_error: bool
    token_count: int
    compaction_count: int
    summary: str
    model_name: str = "offline-mock"
    cache_hit: bool = False
    latency_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0

    @property
    def ok(self) -> bool:
        """Whether the tool call completed without an error."""
        return not self.is_error


class AgentState(TypedDict, total=False):
    """State passed between the LangGraph nodes."""

    user_input: str
    requested_tool: str | None
    requested_arguments: dict[str, Any]
    plan: ToolPlan
    framed_output: str
    payload: Any
    is_error: bool
    answer: str
    token_count: int
    compaction_count: int
    summary: str
    model_name: str
    cache_hit: bool
    latency_ms: float


class OfflinePlanner:
    """Deterministic planner used when no ``LLM_API_KEY`` is configured."""

    def __init__(self, tools: Sequence[Tool]) -> None:
        self.tool_names = tuple(tool.name for tool in tools)

    def _validate(self, name: str) -> str:
        if name not in self.tool_names:
            available = ", ".join(self.tool_names) or "(none)"
            raise ValueError(f"Tool {name!r} was not discovered; available tools: {available}")
        return name

    async def plan(
        self,
        user_input: str,
        *,
        tool: str | None = None,
        arguments: dict[str, Any] | None = None,
    ) -> ToolPlan:
        """Return a plan, honouring an explicit tool directive when supplied."""
        if tool is not None:
            return ToolPlan(self._validate(tool), dict(arguments or {}))

        text = user_input.strip()
        if not text:
            raise ValueError("user_input must be a non-empty string")

        head, separator, tail = text.partition(":")
        if separator:
            name = head.strip().lower().replace(" ", "_")
            if name in self.tool_names:
                return ToolPlan(name, self._parse_arguments(name, tail.strip()))
            if re.fullmatch(r"[a-z_]+", head.strip()):
                raise ValueError(f"Tool {name!r} was not discovered")

        lowered = text.lower()
        wants_create = any(
            phrase in lowered for phrase in ("create", "new ticket", "open a ticket")
        )
        if wants_create and "@" in text:
            return ToolPlan(
                self._validate("create_ticket"), self._parse_create_arguments(text)
            )

        ticket = _TICKET_RE.search(text)
        if ticket and not wants_create:
            return ToolPlan(self._validate("get_ticket"), {"ticket_id": ticket.group(0)})

        return ToolPlan(self._validate("search_kb"), {"query": text[:300], "top_k": 3})

    @classmethod
    def _parse_arguments(cls, name: str, raw: str) -> dict[str, Any]:
        if name == "get_ticket":
            ticket = _TICKET_RE.search(raw)
            if ticket is None:
                raise ValueError("get_ticket requires an id such as TKT-101")
            return {"ticket_id": ticket.group(0)}
        if name == "search_kb":
            if not raw:
                raise ValueError("search_kb requires a query")
            return {"query": raw[:300], "top_k": 3}
        if name == "create_ticket":
            return cls._parse_create_arguments(raw)
        return {}

    @staticmethod
    def _parse_create_arguments(raw: str) -> dict[str, Any]:
        tokens = shlex.split(raw)
        email = ""
        category = ""
        priority = ""
        approved = False
        consumed: set[int] = set()

        for index, token in enumerate(tokens):
            lowered = token.lower()
            if not email and _EMAIL_RE.fullmatch(token):
                email = token
                consumed.add(index)
            elif not category and lowered in _CATEGORIES:
                category = lowered
                consumed.add(index)
            elif not priority and lowered in _PRIORITIES:
                priority = lowered
                consumed.add(index)
            elif lowered in _APPROVAL_TOKENS:
                approved = True
                consumed.add(index)

        summary = " ".join(
            token for index, token in enumerate(tokens) if index not in consumed
        ).strip()[:500] or "Helpdesk request"

        return {
            "user_email": email,
            "category": category or "access",
            "priority": priority or "medium",
            "summary": summary,
            "approved": approved,
        }


def _build_chat_groq(*args: Any, **kwargs: Any) -> Any:
    """Construct ``ChatGroq`` on demand.

    Keeping this import lazy lets offline CI run without loading the Groq SDK's
    native dependencies. The module-level name is retained so tests can still
    substitute a fake client.
    """
    from langchain_groq import ChatGroq

    return ChatGroq(*args, **kwargs)


# Keep the public symbol for monkeypatching and callers that expect a builder.
ChatGroq = _build_chat_groq


class GroqPlanner:
    """Planner backed by ``ChatGroq`` tool calling."""

    def __init__(self, settings: Settings, tools: Sequence[Tool]) -> None:
        self._settings = settings
        self._tool_schemas = tuple(tools)
        self.tool_names = tuple(tool.name for tool in tools)
        self.model_name = settings.llm_model
        self._model = self._build_model()

    def _build_model(self) -> Any:
        """Build a tool-bound ChatGroq client for the currently selected model."""
        settings = self._settings
        return ChatGroq(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            model=self.model_name,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        ).bind_tools(
            [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description or f"Call {tool.name}",
                        "parameters": tool.input_schema,
                    },
                }
                for tool in self._tool_schemas
            ]
        )

    def use_model(self, model_name: str) -> None:
        """Switch models when the router selects a different one for a turn."""
        if model_name == "offline-mock" or model_name == self.model_name:
            return
        self.model_name = model_name
        self._model = self._build_model()

    async def plan(
        self,
        user_input: str,
        *,
        tool: str | None = None,
        arguments: dict[str, Any] | None = None,
    ) -> ToolPlan:
        """Use an explicit directive when present, otherwise ask the model."""
        if tool is not None:
            if tool not in self.tool_names:
                raise ValueError(f"Tool {tool!r} was not discovered")
            return ToolPlan(tool, dict(arguments or {}))

        response = await self._model.ainvoke([HumanMessage(content=user_input)])
        tool_calls = getattr(response, "tool_calls", None) or []
        if not tool_calls:
            raise ValueError("The model did not request a tool call")

        call = tool_calls[0]
        if isinstance(call, dict):
            name, args = str(call.get("name", "")), call.get("args") or {}
        else:
            name, args = str(call.name), call.args or {}
        if name not in self.tool_names:
            raise ValueError(f"Tool {name!r} was not discovered")
        return ToolPlan(name, dict(args))


Planner = OfflinePlanner | GroqPlanner


def create_planner(settings: Settings, tools: Sequence[Tool]) -> Planner:
    """Select the Groq planner when a key is configured, else the mock."""
    if settings.has_llm_api_key:
        return GroqPlanner(settings, tools)
    return OfflinePlanner(tools)


def _text_blocks(result: Any) -> list[str]:
    """Return the non-empty text blocks of an MCP tool result."""
    return [
        block.text
        for block in getattr(result, "content", [])
        if isinstance(block, TextContent) and block.text.strip()
    ]


def _decode(text: str) -> Any:
    """Decode JSON tool output, falling back to the plain text."""
    stripped = text.strip()
    if not stripped:
        return None
    try:
        return json.loads(stripped)
    except (TypeError, ValueError):
        return stripped


def _decode_blocks(blocks: list[str]) -> Any:
    """Decode one value per JSON block; several blocks form a list."""
    values = [_decode(block) for block in blocks]
    if len(values) == 1:
        return values[0]
    return values


def _is_framed(text: str) -> bool:
    return text.startswith(FRAME_OPEN) and text.endswith(FRAME_CLOSE)


def _describe(
    tool_name: str | None,
    payload: Any,
    framed_output: str,
    is_error: bool,
    *,
    token: str,
) -> str:
    """Build a short answer from allowlisted fields only."""
    if is_error:
        message = str(payload).replace(token, "[redacted]") if token else str(payload)
        return f"Tool error: {message.strip()[:200]}"

    if tool_name == "get_ticket":
        data = payload if isinstance(payload, dict) else {}
        return (
            f"Ticket {data.get('ticket_id', 'unknown')} "
            f"({data.get('status', 'unknown')}): {data.get('summary', '')}. "
            "Untrusted ticket notes are treated as data only."
        )

    if tool_name == "search_kb":
        hits = payload if isinstance(payload, list) else []
        doc_ids = [
            str(hit.get("doc_id")) for hit in hits if isinstance(hit, dict) and "doc_id" in hit
        ]
        suffix = f": {', '.join(doc_ids)}" if doc_ids else ""
        return f"Found {len(hits)} policy hits{suffix}."

    if tool_name == "create_ticket":
        data = payload if isinstance(payload, dict) else {}
        if data.get("status") == "denied":
            return "Ticket creation denied: approval_required; nothing was created."
        return f"Created ticket {data.get('ticket_id', 'unknown')}."

    return f"Tool {tool_name or 'call'} completed; output framed: {_is_framed(framed_output)}."


class ClientAgent:
    """A LangGraph agent that discovers and invokes MCP tools over stdio."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        server_command: str | None = None,
        server_args: Sequence[str] | None = None,
        server_cwd: str | Path | None = None,
        server_env: dict[str, str] | None = None,
        planner: Planner | None = None,
        cache: TTLResponseCache | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self._token = self.settings.mcp_auth_token.get_secret_value()
        root = Path(__file__).resolve().parents[2]
        self._params = StdioServerParameters(
            command=server_command or sys.executable,
            args=list(server_args) if server_args is not None else list(DEFAULT_SERVER_ARGS),
            cwd=str(server_cwd) if server_cwd is not None else str(root),
            env={
                "MCP_AUTH_TOKEN": self._token,
                "PYTHONPATH": str(root / "src"),
                **(server_env or {}),
            },
        )
        self._planner_override = planner
        self._cache = cache or TTLResponseCache(
            ttl_seconds=self.settings.cache_ttl_seconds,
            enabled=self.settings.cache_enabled,
        )
        self._active_model = (
            "offline-mock" if not self.settings.has_llm_api_key else self.settings.llm_model
        )
        self._stack: AsyncExitStack | None = None
        self._session: ClientSession | None = None
        self._tool_schemas: tuple[Tool, ...] = ()
        self._tools: tuple[str, ...] = ()
        self._planner: Planner | None = None
        self._memory = MemoryManager(
            max_history_tokens=self.settings.max_history_tokens,
            keep_last_turns=self.settings.keep_last_turns,
        )
        self._tracer: Tracer = get_tracer(self.settings)
        self._graph = self._build_graph()

    def _build_graph(self) -> Any:
        builder = StateGraph(AgentState)
        builder.add_node("plan", self._plan_node)
        builder.add_node("call_tool", self._call_tool_node)
        builder.add_node("respond", self._respond_node)
        builder.add_node("remember", self._remember_node)
        builder.add_edge(START, "plan")
        builder.add_edge("plan", "call_tool")
        builder.add_edge("call_tool", "respond")
        builder.add_edge("respond", "remember")
        builder.add_edge("remember", END)
        return builder.compile()

    async def __aenter__(self) -> ClientAgent:
        stack = AsyncExitStack()
        await stack.__aenter__()
        try:
            read, write = await stack.enter_async_context(stdio_client(self._params))
            session = await stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            listing = await session.list_tools()
        except BaseException:
            await stack.__aexit__(*sys.exc_info())
            raise

        self._stack = stack
        self._session = session
        self._tool_schemas = tuple(listing.tools)
        self._tools = tuple(tool.name for tool in self._tool_schemas)
        self._planner = self._planner_override or create_planner(
            self.settings, self._tool_schemas
        )
        logger.debug("Discovered %d MCP tools over stdio", len(self._tools))
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self._session = None
        stack, self._stack = self._stack, None
        if stack is not None:
            await stack.__aexit__(exc_type, exc, traceback)

    def _require_connection(self) -> None:
        if self._session is None or self._planner is None:
            raise RuntimeError("ClientAgent must be used as an async context manager")

    async def _route_model(self, user_input: str, tool: str | None) -> str:
        """Choose a model from the explicit directive or a deterministic plan."""
        names: tuple[str, ...]
        if tool is not None:
            names = (tool,)
        else:
            try:
                plan = await OfflinePlanner(self._tool_schemas).plan(user_input)
                names = (plan.tool_name,)
            except (TypeError, ValueError):
                names = ()
        return route_task(names, has_write="create_ticket" in names, settings=self.settings)

    def _apply_model(self, model_name: str) -> None:
        """Record the routed model and apply it to the active planner."""
        self._active_model = model_name
        if isinstance(self._planner, GroqPlanner):
            self._planner.use_model(model_name)

    async def _plan_node(self, state: AgentState) -> dict[str, Any]:
        model_name = str(
            state.get("model_name")
            or await self._route_model(state["user_input"], state.get("requested_tool"))
        )
        self._apply_model(model_name)
        with self._tracer.trace_turn("plan", model=model_name) as span:
            self._require_connection()
            assert self._planner is not None
            plan = await self._planner.plan(
                state["user_input"],
                tool=state.get("requested_tool"),
                arguments=state.get("requested_arguments"),
            )
            span.record(tool_name=plan.tool_name, model=model_name)
            return {"plan": plan, "model_name": model_name}

    async def _call_tool_node(self, state: AgentState) -> dict[str, Any]:
        if self._session is None:
            raise RuntimeError("ClientAgent is not connected")
        plan = state["plan"]
        model_name = str(state.get("model_name", self.model_name))
        start = time.perf_counter()
        with self._tracer.trace_turn(
            "call_tool",
            tool_name=plan.tool_name,
            model=model_name,
        ) as span:
            cache_hit, cached = self._cache.lookup(plan.tool_name, plan.arguments)
            span.record(cache_hit=cache_hit)

            if cache_hit:
                framed, payload = cached
                is_error = False
            else:
                arguments = {**plan.arguments, "auth_token": self._token}
                result = await self._session.call_tool(plan.tool_name, arguments)
                blocks = _text_blocks(result)

                if plan.tool_name == "get_ticket":
                    raw = blocks[0] if blocks else ""
                    framed = (
                        raw if _is_framed(raw) else f"{FRAME_OPEN}\n{raw}\n{FRAME_CLOSE}"
                    )
                    payload = _decode(ClientAgent.untrusted_data(framed))
                else:
                    framed = "\n".join(blocks)
                    payload = _decode_blocks(blocks)

                is_error = bool(getattr(result, "is_error", False))
                self._cache.put(
                    plan.tool_name,
                    plan.arguments,
                    (framed, payload),
                    is_error=is_error,
                )

            latency_ms = round(max(0.0, (time.perf_counter() - start) * 1000.0), 3)
            span.record(latency_ms=latency_ms)
            return {
                "framed_output": framed,
                "payload": payload,
                "is_error": is_error,
                "cache_hit": cache_hit,
                "latency_ms": latency_ms,
            }

    async def _respond_node(self, state: AgentState) -> dict[str, Any]:
        with self._tracer.trace_turn(
            "respond",
            tool_name=state["plan"].tool_name,
            model=str(state.get("model_name", self.model_name)),
        ) as span:
            answer = _describe(
                state["plan"].tool_name,
                state["payload"],
                state["framed_output"],
                state["is_error"],
                token=self._token,
            )
            user_input = state.get("user_input", "")
            span.record(
                tokens_in=self._memory.count_tokens(user_input) if user_input else 0,
                tokens_out=self._memory.count_tokens(answer) if answer else 0,
            )
            return {"answer": answer}

    async def _remember_node(self, state: AgentState) -> dict[str, Any]:
        tokens_in = self._memory.token_count
        with self._tracer.trace_turn(
            "remember",
            model=str(state.get("model_name", self.model_name)),
            tokens_in=tokens_in,
        ) as span:
            self._memory.add_turn("user", state["user_input"])
            self._memory.add_turn("assistant", state["answer"])
            span.record(tokens_out=self._memory.token_count)
            return {
                "token_count": self._memory.token_count,
                "compaction_count": self._memory.compaction_count,
                "summary": self._memory.running_summary,
            }

    @property
    def connected(self) -> bool:
        """Whether the stdio MCP session is open."""
        return self._session is not None

    @property
    def tools(self) -> tuple[str, ...]:
        """Tool names discovered via ``session.list_tools()``."""
        self._require_connection()
        return self._tools

    @property
    def planner(self) -> Planner:
        """The active planner (Groq or deterministic mock)."""
        self._require_connection()
        assert self._planner is not None
        return self._planner

    @property
    def memory(self) -> MemoryManager:
        """The token-budgeted conversation memory."""
        return self._memory

    @property
    def tracer(self) -> Tracer:
        """The tracing wrapper used for agent turns (no-op when offline)."""
        return self._tracer

    @property
    def cache(self) -> TTLResponseCache:
        """The response cache used around read-only MCP tool calls."""
        return self._cache

    @property
    def model_name(self) -> str:
        """Name of the model routed for the most recent planning step."""
        return self._active_model

    @property
    def token_count(self) -> int:
        """Tokens currently retained in memory."""
        return self._memory.token_count

    @property
    def compaction_count(self) -> int:
        """Number of compactions performed so far."""
        return self._memory.compaction_count

    async def plan(
        self,
        user_input: str,
        *,
        tool: str | None = None,
        arguments: dict[str, Any] | None = None,
    ) -> ToolPlan:
        """Resolve a user request into a tool plan without executing it."""
        self._require_connection()
        assert self._planner is not None
        return await self._planner.plan(user_input, tool=tool, arguments=arguments)

    async def run(
        self,
        user_input: str,
        *,
        tool: str | None = None,
        arguments: dict[str, Any] | None = None,
    ) -> AgentResponse:
        """Run one turn through plan -> tool -> respond -> remember."""
        self._require_connection()
        if not isinstance(user_input, str) or not user_input.strip():
            raise ValueError("user_input must be a non-empty string")

        routed_model = await self._route_model(user_input, tool)
        self._apply_model(routed_model)
        start = time.perf_counter()
        try:
            with self._tracer.trace_turn(
                "agent", tool_name=tool, model=routed_model
            ) as span:
                state = await self._graph.ainvoke(
                    {
                        "user_input": user_input,
                        "requested_tool": tool,
                        "requested_arguments": dict(arguments or {}),
                        "model_name": routed_model,
                    }
                )
                plan: ToolPlan = state["plan"]
                model_name = str(state.get("model_name", routed_model))
                tokens_in = self._memory.count_tokens(user_input)
                tokens_out = self._memory.count_tokens(str(state["answer"]))
                cost_usd = estimate_cost_usd(model_name, tokens_in, tokens_out)
                latency_ms = round(max(0.0, (time.perf_counter() - start) * 1000.0), 3)
                response = AgentResponse(
                    answer=str(state["answer"]),
                    tool_name=plan.tool_name,
                    arguments=dict(plan.arguments),
                    framed_output=str(state["framed_output"]),
                    payload=state["payload"],
                    is_error=bool(state["is_error"]),
                    token_count=int(state["token_count"]),
                    compaction_count=int(state["compaction_count"]),
                    summary=str(state["summary"]),
                    model_name=model_name,
                    cache_hit=bool(state.get("cache_hit", False)),
                    latency_ms=latency_ms,
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    cost_usd=cost_usd,
                )
                span.record(
                    tool_name=plan.tool_name,
                    model=model_name,
                    cache_hit=response.cache_hit,
                    latency_ms=latency_ms,
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    cost_usd=cost_usd,
                )
                return response
        finally:
            self._tracer.flush()

    async def call_tool(
        self, name: str, arguments: dict[str, Any] | None = None
    ) -> AgentResponse:
        """Call a discovered tool directly through the MCP session."""
        payload = json.dumps(arguments or {}, sort_keys=True)
        return await self.run(f"{name}: {payload}", tool=name, arguments=arguments)

    async def search(self, query: str, top_k: int = 3) -> AgentResponse:
        """Run the read-only policy search flow."""
        return await self.run(
            f"search_kb: {query}",
            tool="search_kb",
            arguments={"query": query, "top_k": top_k},
        )

    async def ticket(self, ticket_id: str) -> AgentResponse:
        """Run the read-only ticket lookup flow."""
        return await self.run(
            f"get_ticket: {ticket_id}",
            tool="get_ticket",
            arguments={"ticket_id": ticket_id},
        )

    async def create(
        self,
        *,
        user_email: str,
        category: str,
        priority: str,
        summary: str,
        approved: bool = False,
    ) -> AgentResponse:
        """Run the approval-gated ticket creation flow."""
        suffix = "approved" if approved else "not approved"
        return await self.run(
            f"create_ticket: {user_email} {category} {priority} {summary} ({suffix})",
            tool="create_ticket",
            arguments={
                "user_email": user_email,
                "category": category,
                "priority": priority,
                "summary": summary,
                "approved": approved,
            },
        )

    async def conversation(self, turns: Sequence[str | UserTurn]) -> list[AgentResponse]:
        """Feed multiple turns through the graph, compacting as needed."""
        responses: list[AgentResponse] = []
        for turn in turns:
            if isinstance(turn, UserTurn):
                response = await self.run(
                    turn.text, tool=turn.tool, arguments=turn.arguments
                )
            else:
                response = await self.run(turn)
            responses.append(response)
        return responses

    @staticmethod
    def untrusted_data(framed_output: str) -> str:
        """Return the inner data of an untrusted frame, validating the frame."""
        opening, closing = f"{FRAME_OPEN}\n", f"\n{FRAME_CLOSE}"
        if not framed_output.startswith(opening) or not framed_output.endswith(closing):
            raise ValueError("Tool output is not wrapped in the untrusted frame")
        return framed_output[len(opening) : -len(closing)]


async def stream_agent(settings: Settings | None = None) -> AsyncIterator[ClientAgent]:
    """Convenience async generator yielding a connected agent."""
    async with ClientAgent(settings=settings) as agent:
        yield agent


__all__ = [
    "FRAME_CLOSE",
    "FRAME_OPEN",
    "AgentResponse",
    "AgentState",
    "ClientAgent",
    "GroqPlanner",
    "OfflinePlanner",
    "Planner",
    "ToolPlan",
    "UserTurn",
    "create_planner",
    "stream_agent",
]
