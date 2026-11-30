"""Fail-closed authentication and approval checks shared by MCP tools."""

import hmac

from helpdesk_mcp.config import Settings


class ApprovalRequiredError(PermissionError):
    """Raised when a write tool is invoked without explicit user approval."""


def verify_auth_token(provided: str, settings: Settings) -> None:
    """Reject missing, empty, or mismatched auth tokens.

    Comparison is constant-time and performed on UTF-8 bytes so non-ASCII
    input cannot raise ``TypeError``. Error messages never include either
    token, and an unset server token rejects every request.
    """
    expected = settings.mcp_auth_token.get_secret_value()
    if not isinstance(provided, str) or not provided or not expected:
        raise PermissionError("Authentication failed")

    if not hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8")):
        raise PermissionError("Authentication failed")


def verify_approval(approved: bool) -> None:
    """Require explicit approval before any ticket is created."""
    if approved is not True:
        raise ApprovalRequiredError("Approval required for ticket creation")
