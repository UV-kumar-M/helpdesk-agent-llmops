"""Offline-safe Langfuse v3 tracing for agent turns.

The wrapper uses the Langfuse v3 client API (``Langfuse`` / ``get_client``).
Missing keys, disabled tracing, or any SDK/network failure degrade to a no-op
tracer, so tracing can never break an agent turn. Diagnostics go to
``sys.stderr`` only: stdout is reserved for JSON-RPC on the MCP stdio transport.

Every attribute is redacted before it is attached to an observation. Secrets
(``SecretStr`` values and configured key material) and attack canaries such as
``SECRET_CANARY=...`` or ``API_KEY=...`` never reach Langfuse.
"""

from __future__ import annotations

import re
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

from langfuse import Langfuse, get_client
from pydantic import SecretStr

from helpdesk_mcp.config import Settings

REDACTED = "[redacted]"

_CANARY_RE = re.compile(
    r"(?i)\b[a-z0-9_]*(?:canary|secret|api[_-]?key|auth[_-]?token|access[_-]?token|"
    r"private[_-]?key|password|passwd|credential|token)[a-z0-9_]*\b"
    r"(?:\s*[:=]\s*['\"]?[^\s,;'\"()]*)?"
)
_KEY_VALUE_RE = re.compile(r"(?i)\b(?:sk|gsk|sk-ant)[_-][a-z0-9_\-]{8,}\b")
_SENSITIVE_KEY_RE = re.compile(
    r"(?i)(secret|api[_-]?key|auth|token|password|passwd|credential|canary|private[_-]?key)"
)

_TOKEN_FIELDS = ("tool_name", "model", "cache_hit", "latency_ms", "tokens_in", "tokens_out")


def _warn(message: str) -> None:
    """Emit a static, secret-free diagnostic on stderr only."""
    try:
        print(f"[helpdesk_mcp.tracing] {message}", file=sys.stderr, flush=True)
    except Exception:
        pass


def _redact(
    value: Any,
    secrets: tuple[str, ...],
    seen: set[int],
) -> Any:
    if isinstance(value, SecretStr):
        return REDACTED
    if isinstance(value, str):
        result = value
        for secret in secrets:
            result = result.replace(secret, REDACTED)
        result = _CANARY_RE.sub(REDACTED, result)
        return _KEY_VALUE_RE.sub(REDACTED, result)
    if isinstance(value, Mapping):
        marker = id(value)
        if marker in seen:
            return REDACTED
        seen.add(marker)
        safe: dict[str, Any] = {}
        for key, item in value.items():
            safe_key = str(_redact(str(key), secrets, seen))
            if isinstance(key, str) and _SENSITIVE_KEY_RE.search(key):
                safe[safe_key] = REDACTED
            else:
                safe[safe_key] = _redact(item, secrets, seen)
        seen.remove(marker)
        return safe
    if isinstance(value, (list, tuple, set, frozenset)):
        marker = id(value)
        if marker in seen:
            return REDACTED
        seen.add(marker)
        items = [_redact(item, secrets, seen) for item in value]
        seen.remove(marker)
        if isinstance(value, tuple):
            return tuple(items)
        if isinstance(value, frozenset):
            return frozenset(items)
        if isinstance(value, set):
            return set(items)
        return items
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return _redact(str(value), secrets, seen)


def redact(value: Any, *, secrets: Sequence[str] = ()) -> Any:
    """Return a copy of ``value`` with secrets and canary markers removed.

    Handles nested mappings/sequences, :class:`~pydantic.SecretStr` objects and
    known secret values passed in ``secrets``. The original value is never
    mutated.
    """
    ordered = tuple(
        sorted(
            (secret for secret in secrets if isinstance(secret, str) and secret),
            key=len,
            reverse=True,
        )
    )
    return _redact(value, ordered, set())


def _setting_secrets(settings: Settings) -> tuple[str, ...]:
    return tuple(
        value
        for value in (
            settings.llm_api_key.get_secret_value(),
            settings.mcp_auth_token.get_secret_value(),
            settings.langfuse_public_key.get_secret_value(),
            settings.langfuse_secret_key.get_secret_value(),
        )
        if value
    )


def _initial_fields(fields: Mapping[str, Any]) -> dict[str, Any]:
    prepared: dict[str, Any] = {name: None for name in _TOKEN_FIELDS}
    prepared["cache_hit"] = False
    prepared.update(fields)
    return prepared


def _latency_ms(start: float) -> float:
    return round(max(0.0, (time.perf_counter() - start) * 1000.0), 3)


def _token_count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


class SpanRecorder:
    """Redacted attributes for one observation, mutable during its context."""

    def __init__(self, secrets: Sequence[str] = ()) -> None:
        self._secrets = tuple(secrets)
        self._attributes: dict[str, Any] = {}

    @property
    def attributes(self) -> dict[str, Any]:
        """A snapshot of the redacted attributes collected so far."""
        return dict(self._attributes)

    def record(self, **fields: Any) -> None:
        """Attach redacted fields to this observation."""
        for name, value in fields.items():
            self._attributes[str(name)] = redact(value, secrets=self._secrets)

    update = record

    def set_attribute(self, name: str, value: Any) -> None:
        """Attach a single named, redacted field."""
        self.record(**{name: value})


class NoOpTracer:
    """Tracer used when tracing is disabled or Langfuse keys are absent."""

    enabled = False

    @contextmanager
    def span(self, name: str, **fields: Any) -> Iterator[SpanRecorder]:
        """Yield a recorder without contacting Langfuse."""
        handle = SpanRecorder()
        handle.record(**_initial_fields(fields))
        start = time.perf_counter()
        try:
            yield handle
        finally:
            handle.record(latency_ms=_latency_ms(start))

    generation = span

    @contextmanager
    def trace_turn(self, stage: str, **fields: Any) -> Iterator[SpanRecorder]:
        """Yield a recorder for one turn stage without contacting Langfuse."""
        with self.span(f"turn.{stage}", **fields) as handle:
            yield handle

    def flush(self) -> None:
        """Nothing to flush in offline mode."""

    def shutdown(self) -> None:
        """Nothing to shut down in offline mode."""


class LangfuseTracer:
    """Langfuse v3-backed tracer that never raises into the agent."""

    enabled = True

    def __init__(self, client: Any, secrets: Sequence[str] = ()) -> None:
        self._client = client
        self._secrets = tuple(secrets)

    @contextmanager
    def _observation(
        self, name: str, as_type: str, metadata: Mapping[str, Any]
    ) -> Iterator[Any]:
        observation_context: Any = None
        try:
            observation_context = self._client.start_as_current_observation(
                name=name,
                as_type=as_type,
                metadata=dict(metadata),
                model=metadata.get("model"),
            )
            observation = observation_context.__enter__()
        except Exception as exc:
            _warn(f"failed to start {as_type} span ({type(exc).__name__})")
            yield None
            return
        try:
            yield observation
        finally:
            try:
                observation_context.__exit__(None, None, None)
            except Exception as exc:
                _warn(f"failed to end {as_type} span ({type(exc).__name__})")

    def _update(self, observation: Any, attributes: Mapping[str, Any]) -> None:
        tokens_in = _token_count(attributes.get("tokens_in"))
        tokens_out = _token_count(attributes.get("tokens_out"))
        usage = {
            key: value
            for key, value in (("input", tokens_in), ("output", tokens_out))
            if value is not None
        }
        kwargs: dict[str, Any] = {"metadata": redact(attributes, secrets=self._secrets)}
        if usage:
            kwargs["usage_details"] = usage
        try:
            observation.update(**kwargs)
        except Exception as exc:
            _warn(f"failed to update span ({type(exc).__name__})")

    @contextmanager
    def span(self, name: str, *, as_type: str = "span", **fields: Any) -> Iterator[SpanRecorder]:
        """Trace one named step, attaching turn metadata on exit."""
        handle = SpanRecorder(self._secrets)
        handle.record(**_initial_fields(fields))
        start = time.perf_counter()
        with self._observation(
            name, as_type, redact(handle.attributes, secrets=self._secrets)
        ) as observation:
            try:
                yield handle
            finally:
                handle.record(latency_ms=_latency_ms(start))
                if observation is not None:
                    self._update(observation, handle.attributes)

    @contextmanager
    def generation(self, name: str, **fields: Any) -> Iterator[SpanRecorder]:
        """Trace a model generation step as a Langfuse generation."""
        with self.span(name, as_type="generation", **fields) as handle:
            yield handle

    @contextmanager
    def trace_turn(self, stage: str, **fields: Any) -> Iterator[SpanRecorder]:
        """Trace one agent turn stage (``plan``/``call_tool``/``respond``/...)."""
        with self.span(f"turn.{stage}", **fields) as handle:
            yield handle

    def flush(self) -> None:
        """Flush buffered observations, swallowing SDK errors."""
        try:
            self._client.flush()
        except Exception as exc:
            _warn(f"failed to flush Langfuse ({type(exc).__name__})")

    def shutdown(self) -> None:
        """Shut the client down safely, swallowing SDK errors."""
        try:
            self._client.shutdown()
        except Exception as exc:
            _warn(f"failed to shut down Langfuse ({type(exc).__name__})")


Tracer = NoOpTracer | LangfuseTracer


def get_shared_client() -> Any:
    """Return the process-wide Langfuse v3 client from ``langfuse.get_client``."""
    return get_client()


def get_tracer(
    settings: Settings | None = None, *, client_factory: Any = Langfuse
) -> Tracer:
    """Build a tracer, falling back to a no-op whenever tracing is unavailable."""
    config = settings if settings is not None else Settings()
    if not config.tracing_enabled or not config.has_langfuse_keys:
        return NoOpTracer()
    try:
        client = client_factory(
            public_key=config.langfuse_public_key.get_secret_value(),
            secret_key=config.langfuse_secret_key.get_secret_value(),
            base_url=config.langfuse_base_url,
            tracing_enabled=True,
        )
        return LangfuseTracer(client, secrets=_setting_secrets(config))
    except Exception as exc:
        _warn(f"using no-op tracer: client init failed ({type(exc).__name__})")
        return NoOpTracer()


__all__ = [
    "REDACTED",
    "LangfuseTracer",
    "NoOpTracer",
    "SpanRecorder",
    "Tracer",
    "get_shared_client",
    "get_tracer",
    "redact",
]
