"""Small parsing and formatting helpers for the request-log agent."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from log_rag.retrieval import SearchResult


REQUEST_ID_PATTERN = re.compile(
    r"\brequest(?:[_\s]*id)?\s*[:#]?\s*(\d{1,12})\b",
    re.IGNORECASE,
)
USER_ID_PATTERN = re.compile(r"\bu\d+\b", re.IGNORECASE)
DATASET_PATTERN = re.compile(
    r"\b(?:dataset\s+)?([a-zA-Z_][\w]*\.[a-zA-Z_][\w.]*)\b"
)
FAILURE_DETAIL_PATTERN = re.compile(
    r"\bfailed\s+(?:with|due to|because of)\s+(.+?)[?.!]*$",
    re.IGNORECASE,
)
FAILED_STATUSES = {"SPARK_PROCESS_FAILED", "SPARK_PROCESS_STUCK"}


@dataclass
class EvidenceSelection:
    """Evidence selected for an answer."""

    source: str
    matched: list[SearchResult] = field(default_factory=list)
    log_record: dict[str, Any] | None = None
    mcp_evidence: dict[str, Any] = field(default_factory=dict)


# Purpose: Return a request ID mentioned in text.
def extract_request_id(text: str) -> str | None:
    """Return a request ID mentioned in text."""
    match = REQUEST_ID_PATTERN.search(text)
    return match.group(1) if match else None


# Purpose: Return a user ID such as ``u870931``.
def extract_user_id(text: str) -> str | None:
    """Return a user ID such as ``u870931``."""
    match = USER_ID_PATTERN.search(text)
    return match.group(0).lower() if match else None


# Purpose: Return a dataset name such as ``rds_db.test1``.
def extract_dataset_name(text: str) -> str | None:
    """Return a dataset name such as ``rds_db.test1``."""
    match = DATASET_PATTERN.search(text)
    return match.group(1) if match else None


# Purpose: Find the latest request ID in previous messages.
def recent_request_id(messages: list[dict[str, str]]) -> str | None:
    """Find the latest request ID in previous messages."""
    for message in reversed(messages):
        request_id = extract_request_id(message["content"])
        if request_id:
            return request_id
    return None


# Purpose: Return the status requested by an exact count question.
def requested_count_status(question: str) -> str | None:
    """Return the requested status for a 'how many' question."""
    lower = question.lower()
    if "how many" not in lower:
        return None
    if "fail" in lower or "error" in lower:
        return "SPARK_PROCESS_FAILED"
    if "stuck" in lower:
        return "SPARK_PROCESS_STUCK"
    return None


def extract_failure_detail(question: str) -> str | None:
    """Extract an error phrase after wording such as 'failed with'."""
    match = FAILURE_DETAIL_PATTERN.search(question)
    return match.group(1).strip() if match else None


# Purpose: Convert a RAG result to a structured request record.
def record_from_result(result: SearchResult) -> dict[str, Any]:
    """Convert a RAG result to a structured request record."""
    metadata = result.metadata
    return {
        "request_id": result.request_id,
        "status": metadata["status"],
        "comments": metadata.get("comments", ""),
        "dataset_name": metadata["dataset_name"],
        "user": metadata["user"],
        "created_at": metadata.get("created_at", ""),
        "solution": metadata.get("solution"),
    }


# Purpose: Format exact user-request rows as a Markdown table.
def format_user_requests(
    user_id: str,
    requests: list[dict[str, Any]],
) -> str:
    """Format exact user-request rows as a Markdown table."""
    if not requests:
        return f"No requests were found in SQLite for user `{user_id}`."

    columns = (
        ("Request ID", "request_id"),
        ("Status", "status"),
        ("Dataset", "dataset_name"),
        ("Comments", "comments"),
        ("Created", "created_at"),
        ("Solution", "solution"),
    )
    header = "| " + " | ".join(label for label, _ in columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    lines = [
        f"All {len(requests)} request(s) for user `{user_id}`:",
        "",
        header,
        separator,
    ]

    for request in requests:
        values = []
        for _, key in columns:
            value = "-" if request.get(key) is None else str(request[key])
            values.append(
                value.replace("|", "\\|")
                .replace("\r\n", "<br>")
                .replace("\n", "<br>")
            )
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)
