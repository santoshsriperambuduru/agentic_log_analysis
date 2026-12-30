"""MCP tools that expose exact request lookups and counts from SQLite."""

from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP

from log_rag.database import (
    count_by_status,
    count_failed,
    get_request,
    initialize_database,
    list_requests_by_user,
)


mcp = FastMCP("request-log-database")


# Purpose: Look up one exact request in the same SQLite database used by Streamlit.
@mcp.tool()
def lookup_request(request_id: str) -> dict[str, Any] | None:
    """Look up one exact request in the same SQLite database used by Streamlit."""
    initialize_database()
    return get_request(request_id)


# Purpose: Return all request records for one exact user ID.
@mcp.tool()
def lookup_requests_by_user(user_id: str) -> dict[str, Any]:
    """Return all request records for one exact user ID."""
    initialize_database()
    return {
        "user_id": user_id,
        "requests": list_requests_by_user(user_id),
    }


# Purpose: Return an exact count of failed Spark requests, optionally for one dataset.
@mcp.tool()
def count_requests(
    status: str,
    dataset_name: str | None = None,
    comment_contains: str | None = None,
) -> dict[str, Any]:
    """Count requests by status, with optional dataset and comment filters."""
    initialize_database()
    return {
        "status": status,
        "dataset_name": dataset_name,
        "comment_contains": comment_contains,
        "count": count_by_status(
            status,
            dataset_name,
            comment_contains=comment_contains,
        ),
    }


@mcp.tool()
def count_failed_requests(
    dataset_name: str | None = None,
    comment_contains: str | None = None,
) -> dict[str, Any]:
    """Count failed requests with optional dataset and comment filters."""
    initialize_database()
    return {
        "dataset_name": dataset_name,
        "comment_contains": comment_contains,
        "count": count_failed(
            dataset_name,
            comment_contains=comment_contains,
        ),
    }


# Purpose: Initialize SQLite and start the MCP server over stdio.
def main() -> None:
    """Initialize SQLite and start the MCP server over stdio."""
    initialize_database()
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
