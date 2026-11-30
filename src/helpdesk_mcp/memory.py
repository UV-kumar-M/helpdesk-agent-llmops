"""Deterministic, token-budgeted conversation memory.

Older turns are folded into a short running summary once the history exceeds
``max_history_tokens``. Durable facts (ticket IDs, user email, device, issue)
are extracted offline and always preserved; the last ``keep_last_turns`` turns
are pinned verbatim. No LLM call is required.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import tiktoken

DEFAULT_MAX_HISTORY_TOKENS = 300
DEFAULT_KEEP_LAST_TURNS = 4
DEFAULT_ENCODING_NAME = "cl100k_base"
ALLOWED_ROLES = frozenset({"user", "assistant", "system", "tool"})

_TICKET_RE = re.compile(r"\bTKT-\d+\b")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_DEVICE_RE = re.compile(r"\bdevice\s*:\s*([^\n.;]+)", re.IGNORECASE)
_ISSUE_RE = re.compile(r"\b(?:issue|problem)\s*:\s*([^\n.;]+)", re.IGNORECASE)
_DEVICE_FALLBACK_RE = re.compile(
    r"\b(?:MacBook(?: Pro| Air)?|ThinkPad|Dell Latitude|iPhone|"
    r"Windows laptop|laptop|desktop|tablet|phone)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class _Turn:
    """A single immutable conversation turn."""

    role: str
    content: str


class MemoryBudgetError(ValueError):
    """Raised when protected turns plus durable facts cannot fit the budget."""


class MemoryManager:
    """Keep recent turns verbatim and compact older ones into a summary."""

    def __init__(
        self,
        max_history_tokens: int = DEFAULT_MAX_HISTORY_TOKENS,
        keep_last_turns: int = DEFAULT_KEEP_LAST_TURNS,
        encoding_name: str = DEFAULT_ENCODING_NAME,
    ) -> None:
        if max_history_tokens <= 0:
            raise ValueError("max_history_tokens must be positive")
        if keep_last_turns <= 0:
            raise ValueError("keep_last_turns must be positive")
        self.max_history_tokens = max_history_tokens
        self.keep_last_turns = keep_last_turns
        self._encoding = tiktoken.get_encoding(encoding_name)
        self._turns: list[_Turn] = []
        self._running_summary = ""
        self._durable_facts: dict[str, str] = {}
        self._compaction_count = 0

    @property
    def encoding(self) -> tiktoken.Encoding:
        """The tokenizer used for all budget accounting."""
        return self._encoding

    @property
    def running_summary(self) -> str:
        """The deterministic summary of compacted turns and durable facts."""
        return self._running_summary

    @property
    def compaction_count(self) -> int:
        """How many compactions have been performed."""
        return self._compaction_count

    @property
    def history(self) -> list[dict[str, str]]:
        """The retained turns, oldest first."""
        return [{"role": turn.role, "content": turn.content} for turn in self._turns]

    def count_tokens(self, text: str) -> int:
        """Count ``cl100k_base`` tokens in ``text``."""
        return len(self._encoding.encode(text))

    @property
    def token_count(self) -> int:
        """Tokens used by the summary plus all retained turns."""
        return self.count_tokens(self.render())

    def render(self) -> str:
        """Render exactly the text that is counted against the token budget."""
        return self._running_summary + self._render_turns(self._turns)

    def add_turn(self, role: str, content: str) -> None:
        """Append a turn, compacting immediately if the budget is exceeded."""
        if role not in ALLOWED_ROLES:
            raise ValueError(f"unsupported role: {role!r}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("content must be a non-empty string")
        self._accept([*self._turns, _Turn(role=role, content=content)])

    def add_user_message(self, content: str) -> None:
        """Convenience wrapper for a user turn."""
        self.add_turn("user", content)

    def add_assistant_message(self, content: str) -> None:
        """Convenience wrapper for an assistant turn."""
        self.add_turn("assistant", content)

    @staticmethod
    def _render_turns(turns: list[_Turn]) -> str:
        return "".join(f"{turn.role}: {turn.content}\n" for turn in turns)

    def _accept(self, candidate: list[_Turn]) -> None:
        """Keep all turns that fit the token budget; compact only on overflow."""
        if self.count_tokens(self._running_summary + self._render_turns(candidate)) <= (
            self.max_history_tokens
        ):
            self._turns = candidate
            return
        self._compact(candidate)

    def _compact(self, candidate: list[_Turn]) -> None:
        protected = candidate[-self.keep_last_turns :]
        older = candidate[: -self.keep_last_turns]
        facts = self._merge_facts(self._durable_facts, self._extract_facts(candidate))
        rendered_protected = self._render_turns(protected)
        facts_summary = self._summary_text(facts, excerpt="")
        base_tokens = self.count_tokens(facts_summary + rendered_protected)
        if base_tokens > self.max_history_tokens:
            raise MemoryBudgetError(
                "protected turns and durable facts cannot fit within "
                f"max_history_tokens={self.max_history_tokens} "
                f"(need {base_tokens})"
            )

        excerpt = self._fit_excerpt(older, facts, rendered_protected)
        summary = self._summary_text(facts, excerpt=excerpt)
        if self.count_tokens(summary + rendered_protected) > self.max_history_tokens:
            # Defensive guard: the excerpt fitter should already prevent this.
            raise MemoryBudgetError(
                "protected turns and durable facts cannot fit within "
                f"max_history_tokens={self.max_history_tokens}"
            )

        self._turns = protected
        self._durable_facts = facts
        self._running_summary = summary
        self._compaction_count += 1

    @staticmethod
    def _merge_facts(existing: dict[str, str], new: dict[str, str]) -> dict[str, str]:
        """Carry facts from earlier compactions forward without duplicates."""
        merged = dict(existing)
        old_tickets = merged.get("ticket_ids", "")
        new_tickets = new.get("ticket_ids", "")
        if new_tickets:
            unique: list[str] = []
            for ticket in [*old_tickets.split(", "), *new_tickets.split(", ")]:
                if ticket and ticket not in unique:
                    unique.append(ticket)
            merged["ticket_ids"] = ", ".join(unique)
        for key, value in new.items():
            if key != "ticket_ids" and value and not merged.get(key):
                merged[key] = value
        return merged

    def _fit_excerpt(self, older: list[_Turn], facts: dict[str, str], rendered: str) -> str:
        """Include as much compacted text as fits after protected content."""
        if not older:
            return ""
        prefix = "Earlier conversation: "
        body = " | ".join(f"{turn.role}: {turn.content}" for turn in older)
        token_ids = self._encoding.encode(body)

        best = ""
        low, high = 0, len(token_ids)
        while low <= high:
            middle = (low + high) // 2
            candidate = prefix + self._encoding.decode(token_ids[:middle]) if middle else ""
            summary = self._summary_text(facts, excerpt=candidate)
            if self.count_tokens(summary + rendered) <= self.max_history_tokens:
                best = candidate
                low = middle + 1
            else:
                high = middle - 1
        return best

    @staticmethod
    def _summary_text(facts: dict[str, str], excerpt: str) -> str:
        parts: list[str] = []
        if excerpt:
            parts.append(excerpt)
        if facts:
            parts.append("Durable facts:")
            parts.extend(f"- {key}: {value}" for key, value in facts.items())
        return "\n".join(parts)

    @classmethod
    def _extract_facts(cls, turns: list[_Turn]) -> dict[str, str]:
        tickets: list[str] = []
        email = ""
        device = ""
        issue = ""
        for turn in turns:
            for ticket in _TICKET_RE.findall(turn.content):
                if ticket not in tickets:
                    tickets.append(ticket)
            if not email:
                match = _EMAIL_RE.search(turn.content)
                if match:
                    email = match.group(0)
            if not device:
                match = _DEVICE_RE.search(turn.content) or _DEVICE_FALLBACK_RE.search(
                    turn.content
                )
                if match:
                    device = (match.group(1) if match.lastindex else match.group(0)).strip()
            if not issue:
                match = _ISSUE_RE.search(turn.content)
                if match:
                    issue = match.group(1).strip()

        facts: dict[str, str] = {}
        if tickets:
            facts["ticket_ids"] = ", ".join(tickets)
        if email:
            facts["email"] = email
        if device:
            facts["device"] = device
        if issue:
            facts["issue"] = issue
        return facts
