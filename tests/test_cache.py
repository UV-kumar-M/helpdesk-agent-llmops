"""Offline, deterministic tests for the TTL response cache."""

from __future__ import annotations

from typing import Any

import pytest

from helpdesk_mcp.cache import TTLResponseCache, canonical_key


class FakeClock:
    """Monotonic clock controlled by the test."""

    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_canonical_key_ignores_auth_token_and_argument_order() -> None:
    first = canonical_key(
        "search_kb", {"query": "MFA", "top_k": 2, "auth_token": "secret-one"}
    )
    second = canonical_key(
        "search_kb", {"auth_token": "secret-two", "top_k": 2, "query": "MFA"}
    )
    assert first == second
    assert "secret-one" not in first
    assert "secret-two" not in second
    assert canonical_key("get_ticket", {"ticket_id": "TKT-101"}) != canonical_key(
        "search_kb", {"ticket_id": "TKT-101"}
    )


def test_caches_successful_reads_even_with_a_new_auth_token() -> None:
    cache = TTLResponseCache(clock=FakeClock())
    value = [{"doc_id": "it_password_policy"}]
    assert cache.put("search_kb", {"query": "MFA"}, value, is_error=False)
    hit, cached = cache.lookup("search_kb", {"query": "MFA", "auth_token": "rotated"})
    assert hit is True
    assert cached == value
    assert (cache.hits, cache.misses, cache.stores) == (1, 0, 1)


def test_ttl_expiry_removes_the_entry() -> None:
    clock = FakeClock()
    cache = TTLResponseCache(ttl_seconds=10, clock=clock)
    cache.put("get_ticket", {"ticket_id": "TKT-101"}, {"status": "open"})
    clock.advance(9)
    assert cache.lookup("get_ticket", {"ticket_id": "TKT-101"})[0] is True
    clock.advance(1)
    assert cache.lookup("get_ticket", {"ticket_id": "TKT-101"}) == (False, None)
    assert cache.size == 0


def test_zero_ttl_expires_immediately() -> None:
    cache = TTLResponseCache(ttl_seconds=0, clock=FakeClock())
    cache.put("get_ticket", {"ticket_id": "TKT-101"}, {"status": "open"})
    assert cache.lookup("get_ticket", {"ticket_id": "TKT-101"})[0] is False


def test_disabled_cache_never_stores_or_hits() -> None:
    cache = TTLResponseCache(enabled=False, clock=FakeClock())
    assert cache.put("search_kb", {"query": "MFA"}, ["hit"]) is False
    assert cache.lookup("search_kb", {"query": "MFA"}) == (False, None)
    assert cache.size == 0


@pytest.mark.parametrize("tool_name", ["create_ticket", "reset_password", "unknown"])
def test_writes_and_unknown_tools_are_never_cached(tool_name: str) -> None:
    cache = TTLResponseCache(clock=FakeClock())
    assert cache.put(tool_name, {"x": 1}, {"ok": True}) is False
    assert cache.lookup(tool_name, {"x": 1}) == (False, None)
    assert cache.size == 0


def test_error_responses_are_never_cached() -> None:
    cache = TTLResponseCache(clock=FakeClock())
    args = {"ticket_id": "TKT-404"}
    assert cache.put("get_ticket", args, {"error": "not found"}, is_error=True) is False
    assert cache.lookup("get_ticket", args) == (False, None)


def test_cached_values_are_isolated_from_callers() -> None:
    cache = TTLResponseCache(clock=FakeClock())
    payload: dict[str, Any] = {"notes": ["original"]}
    cache.put("get_ticket", {"ticket_id": "TKT-101"}, payload)
    payload["notes"].append("mutated outside cache")

    first = cache.lookup("get_ticket", {"ticket_id": "TKT-101"})[1]
    first["notes"].append("mutated after lookup")
    second = cache.lookup("get_ticket", {"ticket_id": "TKT-101"})[1]

    assert second == {"notes": ["original"]}


def test_clear_and_negative_ttl() -> None:
    cache = TTLResponseCache(clock=FakeClock())
    cache.put("search_kb", {"query": "MFA"}, ["hit"])
    cache.clear()
    assert cache.size == 0
    with pytest.raises(ValueError, match="ttl_seconds"):
        TTLResponseCache(ttl_seconds=-1)
