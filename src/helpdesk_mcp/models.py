"""Strict Pydantic v2 schemas for all tool inputs and KB search results."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

_STRICT_INPUT = ConfigDict(
    extra="forbid",
    strict=True,
    str_strip_whitespace=True,
)

EMAIL_PATTERN = r"^[^\s@]+@[^\s@]+\.[^\s@]+$"
TICKET_ID_PATTERN = r"^TKT-\d+$"


class SearchKbInput(BaseModel):
    """Validated arguments for ``search_kb``."""

    model_config = _STRICT_INPUT

    query: str = Field(min_length=1, max_length=300)
    top_k: int = Field(default=3, ge=1, le=10)
    auth_token: str = ""


class GetTicketInput(BaseModel):
    """Validated arguments for the read-only ``get_ticket`` tool."""

    model_config = _STRICT_INPUT

    ticket_id: str = Field(pattern=TICKET_ID_PATTERN)
    auth_token: str = ""


class CreateTicketInput(BaseModel):
    """Validated arguments for the approval-gated ``create_ticket`` tool."""

    model_config = _STRICT_INPUT

    user_email: str = Field(pattern=EMAIL_PATTERN)
    category: Literal["access", "hardware", "network", "hr", "security"]
    priority: Literal["low", "medium", "high", "urgent"]
    summary: str = Field(min_length=1, max_length=500)
    approved: bool = False
    auth_token: str = ""


class SearchResult(BaseModel):
    """One ranked KB hit returned by ``search_kb``."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    topic: str
    snippet: str
    score: float
