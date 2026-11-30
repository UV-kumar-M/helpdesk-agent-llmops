"""Authenticated helpdesk MCP agent package."""

from helpdesk_mcp.config import Settings
from helpdesk_mcp.models import (
    CreateTicketInput,
    GetTicketInput,
    SearchKbInput,
    SearchResult,
)
from helpdesk_mcp.security import ApprovalRequiredError, verify_approval, verify_auth_token

__all__ = [
    "ApprovalRequiredError",
    "CreateTicketInput",
    "GetTicketInput",
    "SearchKbInput",
    "SearchResult",
    "Settings",
    "verify_approval",
    "verify_auth_token",
]
