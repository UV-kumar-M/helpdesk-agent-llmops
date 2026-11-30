"""Offline, deterministic tests for Langfuse tracing and secret redaction."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import SecretStr

from helpdesk_mcp.client_agent import ClientAgent, OfflinePlanner, ToolPlan
from helpdesk_mcp.config import Settings
from helpdesk_mcp.tracing import (
    REDACTED,
    LangfuseTracer,
    NoOpTracer,
    SpanRecorder,
    get_tracer,
    redact,
)

SECRET_VALUE = "top-secret-value-9876"
CANARY_VALUE = "canary-424242"
KEY_VALUE = "sk-live-abcdefgh1234"


class FakeObservation:
    """Minimal v3-style observation that records update calls."""

    def __init__(self, client: FakeClient, kwargs: dict[str, Any]) -> None:
        self.client = client
        self.kwargs = kwargs
        self.ended = False

    def __enter__(self) -> FakeObservation:
        return self

    def __exit__(self, *_: Any) -> bool:
        self.ended = True
        return False

    def update(self, **kwargs: Any) -> None:
        self.client.updates.append((self.kwargs["name"], kwargs))


class FakeClient:
    """Capture all observation calls without any network access."""

    def __init__(self) -> None:
        self.started: list[dict[str, Any]] = []
        self.updates: list[tuple[str, dict[str, Any]]] = []
        self.flushes = 0
        self.shutdowns = 0

    def start_as_current_observation(self, **kwargs: Any) -> FakeObservation:
        self.started.append(dict(kwargs))
        return FakeObservation(self, kwargs)

    def flush(self) -> None:
        self.flushes += 1

    def shutdown(self) -> None:
        self.shutdowns += 1


def make_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "langfuse_public_key": SecretStr("pk-test"),
        "langfuse_secret_key": SecretStr("sk-test"),
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


class StageTracer:
    """Record the stages wired into the agent graph."""

    enabled = False

    def __init__(self) -> None:
        self.stages: list[str] = []
        self.metadata: list[dict[str, Any]] = []
        self.flushes = 0

    @contextmanager
    def trace_turn(self, stage: str, **fields: Any) -> Iterator[SpanRecorder]:
        handle = SpanRecorder()
        handle.record(**fields)
        self.stages.append(stage)
        self.metadata.append(handle.attributes)
        yield handle

    def flush(self) -> None:
        self.flushes += 1


@pytest.mark.parametrize(
    "overrides",
    [
        {"langfuse_public_key": SecretStr(""), "langfuse_secret_key": SecretStr("")},
        {"langfuse_public_key": SecretStr("pk-only"), "langfuse_secret_key": SecretStr("")},
        {"langfuse_public_key": SecretStr(""), "langfuse_secret_key": SecretStr("sk-only")},
        {"tracing_enabled": False},
    ],
)
def test_get_tracer_falls_back_to_noop_without_usable_keys(
    overrides: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden_client(**_: Any) -> None:
        raise AssertionError("Langfuse client must not be created")

    monkeypatch.setattr("helpdesk_mcp.tracing.Langfuse", forbidden_client)

    tracer = get_tracer(make_settings(**overrides), client_factory=forbidden_client)

    assert isinstance(tracer, NoOpTracer)
    assert tracer.enabled is False


def test_get_tracer_uses_langfuse_v3_client_when_keys_are_present() -> None:
    built: list[dict[str, Any]] = []

    def factory(**kwargs: Any) -> FakeClient:
        built.append(kwargs)
        return FakeClient()

    tracer = get_tracer(make_settings(), client_factory=factory)

    assert isinstance(tracer, LangfuseTracer)
    assert tracer.enabled is True
    assert built == [
        {
            "public_key": "pk-test",
            "secret_key": "sk-test",
            "base_url": "https://cloud.langfuse.com",
            "tracing_enabled": True,
        }
    ]


def test_get_tracer_never_raises_when_client_init_fails(capsys: pytest.CaptureFixture[str]) -> None:
    def broken_client(**_: Any) -> None:
        raise RuntimeError("no-network")

    tracer = get_tracer(make_settings(), client_factory=broken_client)

    assert isinstance(tracer, NoOpTracer)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "RuntimeError" in captured.err


def test_noop_span_is_safe_and_records_latency(monkeypatch: pytest.MonkeyPatch) -> None:
    ticks = iter([1.0, 1.25])
    monkeypatch.setattr("helpdesk_mcp.tracing.time.perf_counter", lambda: next(ticks, 1.25))
    tracer = get_tracer(Settings(_env_file=None))

    with tracer.span("plan", model="offline-mock", tool_name="search_kb") as span:
        assert isinstance(span, SpanRecorder)
        span.set_attribute("note", SecretStr("never-sent"))

    assert span.attributes["model"] == "offline-mock"
    assert span.attributes["tool_name"] == "search_kb"
    assert span.attributes["cache_hit"] is False
    assert span.attributes["latency_ms"] == 250.0
    assert span.attributes["note"] == REDACTED
    tracer.flush()


def test_span_and_generation_attach_turn_metadata_and_redact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ticks = iter([2.0, 2.01, 3.0, 3.005])
    monkeypatch.setattr("helpdesk_mcp.tracing.time.perf_counter", lambda: next(ticks, 3.005))
    client = FakeClient()
    tracer = LangfuseTracer(client, secrets=(SECRET_VALUE,))

    with tracer.span(
        "turn.plan",
        tool_name="search_kb",
        model="offline-mock",
        cache_hit=False,
        tokens_in=7,
    ) as span:
        span.record(
            note=f"SECRET_CANARY={CANARY_VALUE} and auth_token={SECRET_VALUE}",
            auth_token=SecretStr(SECRET_VALUE),
        )

    with tracer.generation("turn.respond", model="offline-mock", tokens_out=13):
        pass

    assert [call["as_type"] for call in client.started] == ["span", "generation"]
    assert [call["name"] for call in client.started] == ["turn.plan", "turn.respond"]

    plan_metadata = client.started[0]["metadata"]
    assert plan_metadata["tool_name"] == "search_kb"
    assert plan_metadata["model"] == "offline-mock"
    assert plan_metadata["cache_hit"] is False
    assert plan_metadata["latency_ms"] is None

    update = client.updates[0][1]
    assert update["metadata"]["latency_ms"] == 10.0
    assert update["usage_details"] == {"input": 7}
    serialized = repr(update)
    for leaked in (SECRET_VALUE, CANARY_VALUE, "SECRET_CANARY", KEY_VALUE):
        assert leaked not in serialized
    assert client.updates[1][1]["usage_details"] == {"output": 13}


def test_redact_removes_secrets_canaries_and_nested_values() -> None:
    value = {
        "auth_token": SecretStr(SECRET_VALUE),
        "api_key": KEY_VALUE,
        "text": (
            f"SECRET_CANARY={CANARY_VALUE} MCP_AUTH_TOKEN={SECRET_VALUE} "
            "password: hunter2"
        ),
        "nested": [{"secret": "another-secret"}, f"api_key: {KEY_VALUE}"],
    }

    result = redact(value, secrets=(SECRET_VALUE,))
    serialized = repr(result)

    for leaked in (
        SECRET_VALUE,
        CANARY_VALUE,
        KEY_VALUE,
        "SECRET_CANARY",
        "MCP_AUTH_TOKEN",
        "api_key",
        "another-secret",
        "hunter2",
    ):
        assert leaked not in serialized
    assert serialized.count(REDACTED) >= 5
    assert value["text"].startswith("SECRET_CANARY")  # input is unchanged


def test_tracing_failures_never_raise_into_the_agent(
    capsys: pytest.CaptureFixture[str],
) -> None:
    class BrokenClient:
        def start_as_current_observation(self, **_: Any) -> Any:
            raise RuntimeError("offline")

        def flush(self) -> None:
            raise OSError("offline")

    tracer = LangfuseTracer(BrokenClient(), secrets=(SECRET_VALUE,))

    with tracer.span("plan") as span:
        span.record(note=SECRET_VALUE)
    tracer.flush()

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "RuntimeError" in captured.err
    assert "OSError" in captured.err
    assert SECRET_VALUE not in captured.err


def test_observation_update_failure_is_swallowed(
    capsys: pytest.CaptureFixture[str],
) -> None:
    class BrokenObservation:
        def __enter__(self) -> BrokenObservation:
            return self

        def __exit__(self, *_: Any) -> bool:
            return False

        def update(self, **_: Any) -> None:
            raise ValueError("update-failed")

    class ClientWithBrokenObservation:
        def start_as_current_observation(self, **_: Any) -> BrokenObservation:
            return BrokenObservation()

    tracer = LangfuseTracer(ClientWithBrokenObservation())

    with tracer.span("respond"):
        pass

    assert "ValueError" in capsys.readouterr().err


def test_agent_exceptions_still_propagate_through_tracing() -> None:
    tracer = get_tracer(Settings(_env_file=None))

    with pytest.raises(ValueError, match="agent failure"):
        with tracer.span("plan"):
            raise ValueError("agent failure")


async def test_client_agent_wires_all_graph_stages_to_tracer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stages = StageTracer()
    monkeypatch.setattr("helpdesk_mcp.client_agent.get_tracer", lambda _: stages)
    agent = ClientAgent(
        settings=Settings(_env_file=None, mcp_auth_token=SecretStr("token-secret-xyz"))
    )
    assert agent.tracer is stages

    agent._session = object()  # type: ignore[assignment]
    agent._planner = OfflinePlanner([SimpleNamespace(name="search_kb")])  # type: ignore[assignment]

    planned = await agent._plan_node(
        {
            "user_input": "MFA policy",
            "requested_tool": "search_kb",
            "requested_arguments": {"query": "MFA"},
        }
    )
    plan = planned["plan"]
    assert isinstance(plan, ToolPlan)

    responded = await agent._respond_node(
        {
            "plan": plan,
            "payload": [],
            "framed_output": "",
            "is_error": False,
            "user_input": "MFA policy",
        }
    )
    remembered = await agent._remember_node(
        {"user_input": "MFA policy", "answer": responded["answer"]}
    )

    assert stages.stages == ["plan", "respond", "remember"]
    assert "token-secret-xyz" not in repr(stages.metadata)
    assert remembered["token_count"] == agent.memory.token_count
