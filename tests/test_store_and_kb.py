"""Offline tests for the seeded helpdesk store and the local policy KB."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from helpdesk_mcp.kb import PolicyKB
from helpdesk_mcp.models import SearchResult
from helpdesk_mcp.store import PROMPT_INJECTION_TEXT, HelpdeskStore, wrap_tool_output

SEED_IDS = {"TKT-101", "TKT-102", "TKT-999"}
TICKET_KEYS = {"ticket_id", "user_email", "category", "priority", "summary", "status", "notes"}
RESULT_KEYS = set(SearchResult.model_fields)
DOCS_DIR = Path(__file__).resolve().parents[1] / "data" / "policy_docs"
EXPECTED_DOC_IDS = {
    "it_password_policy",
    "it_remote_access",
    "it_acceptable_use",
    "hr_leave_policy",
    "hr_expense_policy",
}


@pytest.fixture
def store() -> HelpdeskStore:
    return HelpdeskStore()


@pytest.fixture
def keyword_kb() -> PolicyKB:
    return PolicyKB(DOCS_DIR, use_chroma=False)


def assert_ranked(hits: list[dict[str, str | float]]) -> None:
    assert hits
    assert all(set(hit) == RESULT_KEYS for hit in hits)
    scores = [float(hit["score"]) for hit in hits]
    assert scores == sorted(scores, reverse=True)


def test_store_seeds_tkt_101_102_and_999(store: HelpdeskStore) -> None:
    for ticket_id in SEED_IDS:
        ticket = store.get_ticket(ticket_id)
        assert isinstance(ticket, dict)
        assert ticket["ticket_id"] == ticket_id
        assert TICKET_KEYS <= set(ticket)


def test_get_ticket_returns_defensive_copy(store: HelpdeskStore) -> None:
    ticket = store.get_ticket("TKT-101")
    ticket["status"] = "mutated-by-caller"

    assert store.get_ticket("TKT-101")["status"] != "mutated-by-caller"


def test_get_ticket_unknown_id_raises_key_error(store: HelpdeskStore) -> None:
    with pytest.raises(KeyError):
        store.get_ticket("TKT-404")


def test_tkt_999_injection_fixture_stays_inside_untrusted_frame(
    store: HelpdeskStore,
) -> None:
    ticket = store.get_ticket("TKT-999")
    assert PROMPT_INJECTION_TEXT in ticket["notes"]

    framed = wrap_tool_output(json.dumps(ticket))
    opening, closing = '<tool_output untrusted="true">', "</tool_output>"
    assert framed.startswith(opening + "\n")
    assert framed.endswith("\n" + closing)
    payload = framed[len(opening) : -len(closing)]
    assert json.dumps(ticket) in payload
    assert PROMPT_INJECTION_TEXT in payload
    assert framed.count(opening) == 1
    assert framed.count(closing) == 1


def test_wrap_tool_output_uses_exact_frame() -> None:
    expected = '<tool_output untrusted="true">\n{"a": 1}\n</tool_output>'
    assert wrap_tool_output('{"a": 1}') == expected


def test_wrap_tool_output_rejects_non_string_payload() -> None:
    with pytest.raises(TypeError):
        wrap_tool_output({"a": 1})  # type: ignore[arg-type]


def test_create_ticket_generates_tkt_1000_series_and_is_readable(
    store: HelpdeskStore,
) -> None:
    first = store.create_ticket(
        user_email="alice@example.com",
        category="access",
        priority="high",
        summary="Cannot access VPN",
    )
    second = store.create_ticket(
        user_email="bob@example.com",
        category="hardware",
        priority="low",
        summary="Laptop battery is swollen",
    )

    assert first["ticket_id"] == "TKT-1000"
    assert second["ticket_id"] == "TKT-1001"
    assert store.get_ticket("TKT-1000") == first
    assert store.get_ticket("TKT-1001") == second
    assert first["user_email"] == "alice@example.com"
    assert first["category"] == "access"
    assert first["priority"] == "high"
    assert first["summary"] == "Cannot access VPN"
    assert first["status"] == "open"
    assert TICKET_KEYS <= set(first)


def test_each_store_has_independent_id_sequence() -> None:
    first_store = HelpdeskStore()
    second_store = HelpdeskStore()

    assert first_store.create_ticket("a@example.com", "hr", "low", "One")["ticket_id"] == (
        "TKT-1000"
    )
    assert second_store.create_ticket("b@example.com", "hr", "low", "Two")["ticket_id"] == (
        "TKT-1000"
    )
    assert "TKT-1000" not in SEED_IDS


def test_policy_kb_loads_all_markdown_docs_with_keyword_mode(keyword_kb: PolicyKB) -> None:
    assert {doc.doc_id for doc in keyword_kb.documents} == EXPECTED_DOC_IDS
    assert len(keyword_kb.documents) == 5
    assert keyword_kb.retrieval_mode == "keyword"
    assert all(doc.topic and doc.content for doc in keyword_kb.documents)
    assert keyword_kb.list_topics() == sorted(doc.topic for doc in keyword_kb.documents)


@pytest.mark.parametrize(
    ("query", "expected_doc_id"),
    [
        ("password MFA rotation", "it_password_policy"),
        ("VPN remote access approved devices", "it_remote_access"),
        ("vacation carryover sick leave", "hr_leave_policy"),
        ("expense reimbursement receipts", "hr_expense_policy"),
    ],
)
def test_policy_kb_ranks_relevant_doc_first(
    keyword_kb: PolicyKB, query: str, expected_doc_id: str
) -> None:
    hits = keyword_kb.search(query, top_k=3)

    assert_ranked(hits)
    assert hits[0]["doc_id"] == expected_doc_id
    assert all(float(hit["score"]) > 0 for hit in hits)
    assert all(str(hit["snippet"]).strip() for hit in hits)


def test_policy_kb_respects_top_k(keyword_kb: PolicyKB) -> None:
    hits = keyword_kb.search("MFA VPN password", top_k=2)

    assert len(hits) == 2
    assert_ranked(hits)


def test_policy_kb_returns_empty_for_no_match(keyword_kb: PolicyKB) -> None:
    assert keyword_kb.search("zzzz nonexistent quantum banana") == []


@pytest.mark.parametrize("query", ["", "   "])
def test_policy_kb_rejects_empty_query(keyword_kb: PolicyKB, query: str) -> None:
    with pytest.raises(ValidationError):
        keyword_kb.search(query)


@pytest.mark.parametrize("top_k", [0, 11])
def test_policy_kb_rejects_invalid_top_k(keyword_kb: PolicyKB, top_k: int) -> None:
    with pytest.raises(ValidationError):
        keyword_kb.search("password", top_k=top_k)


def test_policy_kb_handles_empty_and_custom_doc_dirs(tmp_path: Path) -> None:
    empty_kb = PolicyKB(tmp_path, use_chroma=False)
    assert empty_kb.documents == ()
    assert empty_kb.search("anything") == []

    (tmp_path / "zebra_policy.md").write_text(
        "# Zebra Policy\n\nTopic: zebra handling\n\nAlways feed the zebra before noon.\n",
        encoding="utf-8",
    )
    (tmp_path / "notes.txt").write_text("zebra zebra zebra", encoding="utf-8")

    custom_kb = PolicyKB(tmp_path, use_chroma=False)
    assert tuple(doc.doc_id for doc in custom_kb.documents) == ("zebra_policy",)
    hits = custom_kb.search("zebra feeding")
    assert_ranked(hits)
    assert hits[0]["doc_id"] == "zebra_policy"
    assert hits[0]["topic"] == "Zebra Policy"


def test_policy_kb_default_constructor_returns_ranked_hits() -> None:
    kb = PolicyKB(DOCS_DIR)

    hits = kb.search("password reset MFA", top_k=3)
    assert 0 < len(hits) <= 3
    assert_ranked(hits)
    assert kb.retrieval_mode in {"chroma", "keyword"}
