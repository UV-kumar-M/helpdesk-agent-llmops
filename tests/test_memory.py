"""Offline, deterministic tests for token-budgeted conversation memory."""

from __future__ import annotations

import pytest
import tiktoken

from helpdesk_mcp.memory import MemoryBudgetError, MemoryManager

MAX_HISTORY_TOKENS = 300
KEEP_LAST_TURNS = 4
FILLER = (
    " Please keep this detailed history available for the support review."
    " Include all relevant context."
)

TICKET_IDS = ("TKT-101", "TKT-1000")
USER_EMAIL = "alice@example.com"
DEVICE = "MacBook Pro"
ISSUE = "VPN login failure"


def make_manager(**overrides: int) -> MemoryManager:
    """Build a manager with the specified defaults unless explicitly overridden."""
    options = {
        "max_history_tokens": MAX_HISTORY_TOKENS,
        "keep_last_turns": KEEP_LAST_TURNS,
    }
    options.update(overrides)
    return MemoryManager(**options)


def conversation() -> list[tuple[str, str]]:
    """Twelve turns whose durable facts appear only in the oldest turns."""
    turns = [
        ("user", f"Hi, ticket {TICKET_IDS[0]} is still open for {USER_EMAIL}."),
        ("assistant", "Thanks Alice. Which device are you using and what is the issue?"),
        ("user", f"Device: {DEVICE}. Issue: {ISSUE}."),
        ("assistant", f"I logged the follow-up as {TICKET_IDS[1]}."),
        ("user", "Can you also check whether the VPN client needs an update?"),
        ("assistant", "The client version looks current on my side."),
        ("user", "What about the Wi-Fi driver?"),
        ("assistant", "No driver update is pending."),
        ("user", "Please summarize the next steps."),
        ("assistant", "Retry the connection after the maintenance window closes."),
        ("user", "Understood, thanks."),
        ("assistant", "You are welcome; write back if anything changes."),
    ]
    return [(role, content + FILLER) for role, content in turns]


def raw_tokens(turns: list[tuple[str, str]], manager: MemoryManager) -> int:
    """Count tokens for the uncompacted conversation."""
    return manager.count_tokens("".join(f"{role}: {content}\n" for role, content in turns))


def test_defaults_use_cl100k_base_and_configured_budget() -> None:
    manager = MemoryManager()

    assert manager.max_history_tokens == MAX_HISTORY_TOKENS
    assert manager.keep_last_turns == KEEP_LAST_TURNS
    assert manager.encoding.name == "cl100k_base"
    assert manager.count_tokens("token budget") == len(
        tiktoken.get_encoding("cl100k_base").encode("token budget")
    )


def test_ten_plus_turns_overflow_before_compaction_then_stay_within_budget() -> None:
    turns = conversation()
    manager = make_manager()

    assert len(turns) >= 10
    assert raw_tokens(turns, manager) > MAX_HISTORY_TOKENS

    for role, content in turns:
        manager.add_turn(role, content)

    assert manager.compaction_count >= 1
    assert manager.token_count <= MAX_HISTORY_TOKENS
    assert manager.token_count == manager.count_tokens(manager.render())
    assert len(manager.history) <= KEEP_LAST_TURNS
    assert [message["content"] for message in manager.history] == [
        content for _, content in turns[-KEEP_LAST_TURNS:]
    ]


def test_durable_facts_are_retained_in_summary_after_older_turns_are_compacted() -> None:
    manager = make_manager()
    for role, content in conversation():
        manager.add_turn(role, content)

    summary = manager.running_summary
    compacted_history = "".join(message["content"] for message in manager.history)

    for fact in (*TICKET_IDS, USER_EMAIL, DEVICE, ISSUE):
        assert fact in summary
        assert fact not in compacted_history


def test_no_compaction_while_all_turns_fit_the_budget() -> None:
    manager = make_manager(max_history_tokens=1000)

    for index in range(10):
        role = "user" if index % 2 == 0 else "assistant"
        manager.add_turn(role, f"Turn {index}")

    assert manager.compaction_count == 0
    assert len(manager.history) == 10
    assert manager.running_summary == ""


def test_protected_turns_that_cannot_fit_raise_explicit_error() -> None:
    manager = make_manager(max_history_tokens=10)
    long_turn = "A long detailed support exchange. " * 5

    with pytest.raises(MemoryBudgetError, match="cannot fit"):
        for index in range(6):
            role = "user" if index % 2 == 0 else "assistant"
            manager.add_turn(role, long_turn)


def test_durable_facts_that_cannot_fit_raise_explicit_error() -> None:
    encoding = tiktoken.get_encoding("cl100k_base")
    long_issue = f"{ISSUE} " * 20
    fact_turn = (
        f"Ticket {TICKET_IDS[0]} {TICKET_IDS[1]} for {USER_EMAIL}. "
        f"Device: {DEVICE}. Issue: {long_issue}."
    )
    recent_turns = [("user", "ok"), ("assistant", "fine"), ("user", "yes"), ("assistant", "done")]
    budget = len(encoding.encode(fact_turn)) + sum(
        len(encoding.encode(content)) for _, content in recent_turns
    )
    manager = make_manager(max_history_tokens=budget)

    with pytest.raises(MemoryBudgetError, match="cannot fit"):
        manager.add_turn("user", fact_turn)
        for role, content in recent_turns:
            manager.add_turn(role, content)
