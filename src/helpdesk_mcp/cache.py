"""In-process TTL cache for successful, read-only MCP tool results.

Keys are SHA-256 digests of canonical JSON over ``(tool_name, args)`` with any
``auth_token`` argument removed, so tokens are neither stored nor compared.
Only ``search_kb`` and ``get_ticket`` results are cacheable; writes and error
responses always bypass the cache. The clock is injectable for deterministic
tests and defaults to :func:`time.monotonic`.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

READ_ONLY_TOOLS = frozenset({"search_kb", "get_ticket"})


@dataclass(frozen=True, slots=True)
class _Entry:
    """One cached value with its monotonic expiry time."""

    value: Any
    expires_at: float


def canonical_key(tool_name: str, args: Mapping[str, Any]) -> str:
    """Return a stable, secret-free digest for a tool call."""
    safe_args = {
        str(name): value
        for name, value in args.items()
        if str(name).lower() != "auth_token"
    }
    payload = json.dumps(
        [tool_name, safe_args],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class TTLResponseCache:
    """Cache successful read-only tool responses for ``ttl_seconds``."""

    def __init__(
        self,
        ttl_seconds: int = 300,
        enabled: bool = True,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if ttl_seconds < 0:
            raise ValueError("ttl_seconds must be non-negative")
        self.ttl_seconds = ttl_seconds
        self.enabled = enabled
        self._clock = clock
        self._entries: dict[str, _Entry] = {}
        self.hits = 0
        self.misses = 0
        self.stores = 0

    def key_for(self, tool_name: str, args: Mapping[str, Any]) -> str:
        """Return the canonical key used for this tool call."""
        return canonical_key(tool_name, args)

    def is_cacheable(self, tool_name: str, *, is_error: bool = False) -> bool:
        """Whether results for ``tool_name`` may be cached."""
        return self.enabled and tool_name in READ_ONLY_TOOLS and not is_error

    def lookup(self, tool_name: str, args: Mapping[str, Any]) -> tuple[bool, Any]:
        """Return ``(hit, value)``; misses and expired entries yield ``(False, None)``."""
        if not self.is_cacheable(tool_name):
            return False, None
        key = self.key_for(tool_name, args)
        entry = self._entries.get(key)
        now = self._clock()
        if entry is None or now >= entry.expires_at:
            if entry is not None:
                del self._entries[key]
            self.misses += 1
            return False, None
        self.hits += 1
        return True, deepcopy(entry.value)

    def put(
        self,
        tool_name: str,
        args: Mapping[str, Any],
        value: Any,
        *,
        is_error: bool = False,
    ) -> bool:
        """Store a successful read-only value; return whether it was cached."""
        if not self.is_cacheable(tool_name, is_error=is_error):
            return False
        self._entries[self.key_for(tool_name, args)] = _Entry(
            deepcopy(value), self._clock() + self.ttl_seconds
        )
        self.stores += 1
        return True

    def clear(self) -> None:
        """Drop all cached values."""
        self._entries.clear()

    @property
    def size(self) -> int:
        """Number of unexpired cached values."""
        now = self._clock()
        for key, entry in list(self._entries.items()):
            if now >= entry.expires_at:
                del self._entries[key]
        return len(self._entries)


__all__ = ["READ_ONLY_TOOLS", "TTLResponseCache", "canonical_key"]
