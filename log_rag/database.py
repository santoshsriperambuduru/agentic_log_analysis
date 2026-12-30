"""SQLite schema and persistence helpers for requests, RAG chunks, and chat history."""

from __future__ import annotations

import json
import os
import random
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator


DEFAULT_DB_PATH = Path(__file__).resolve().parents[1] / "data" / "requests.db"

STATUSES = (
    "SPARK_PROCESS_COMPLETE",
    "SPARK_PROCESS_FAILED",
    "SPARK_PROCESS_STUCK",
    "SPARK_PROCESS_RUNNING",
)

FAILURE_COMMENTS = (
    "Out of memory issue on the executor",
    "Executor lost during shuffle; check cluster capacity and retry",
    "Job failed because the input schema did not match the target table",
    "Permission denied while writing to the destination dataset",
    "Spark task failed after repeated connection timeouts",
)

STUCK_COMMENTS = (
    "Processing stuck as there is processing on same dataset which is pending",
    "Waiting for a prior write to release the dataset lock",
)

SUCCESS_COMMENTS = (
    "SUCCESSFUL_COMPLETE",
    "Upload validated and committed successfully",
    "All records processed and dataset updated",
)


# Purpose: Return the configured SQLite database path.
def get_db_path() -> Path:
    """Return the configured SQLite database path."""
    return Path(os.environ.get("REQUESTS_DB_PATH", str(DEFAULT_DB_PATH))).resolve()


# Purpose: Open a SQLite connection with foreign keys enabled and row dictionaries.
def connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys enabled and row dictionaries."""
    path = Path(db_path) if db_path else get_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


# Purpose: Yield a transaction-enabled connection and always close it afterward.
@contextmanager
def database_connection(
    db_path: str | Path | None = None,
) -> Iterator[sqlite3.Connection]:
    """Yield a transaction-enabled connection and always close it afterward."""
    connection = connect(db_path)
    try:
        with connection:
            yield connection
    finally:
        connection.close()


# Purpose: Create the request and structured RAG tables and seed mock rows once.
def initialize_database(db_path: str | Path | None = None, seed_count: int = 1000) -> None:
    """Create the request and structured RAG tables and seed mock rows once."""
    with database_connection(db_path) as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS requests (
                request_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                comments TEXT NOT NULL,
                dataset_name TEXT NOT NULL,
                user TEXT NOT NULL,
                created_at TEXT NOT NULL,
                solution TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_requests_dataset_status
                ON requests(dataset_name, status);
            CREATE TABLE IF NOT EXISTS rag_chunks (
                chunk_id TEXT PRIMARY KEY,
                request_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                content TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(request_id) REFERENCES requests(request_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_rag_chunks_request
                ON rag_chunks(request_id);
            CREATE TABLE IF NOT EXISTS conversation_messages (
                message_id INTEGER PRIMARY KEY AUTOINCREMENT,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        current_count = connection.execute("SELECT COUNT(*) FROM requests").fetchone()[0]
        if current_count == 0:
            _seed_requests(connection, seed_count)
        _ensure_log_chunks(connection)


# Purpose: Insert deterministic example and mock request records.
def _seed_requests(connection: sqlite3.Connection, count: int) -> None:
    """Insert deterministic example and mock request records."""
    if count < 3:
        raise ValueError("seed_count must be at least 3")
    now = datetime.now(timezone.utc)
    examples = [
        ("1", "SPARK_PROCESS_COMPLETE", "SUCCESSFUL_COMPLETE", "rds_db.test", "u878689"),
        ("2", "SPARK_PROCESS_FAILED", "Out of memory issue on the executor", "rds_db.test1", "u896789"),
        ("3", "SPARK_PROCESS_STUCK", STUCK_COMMENTS[0], "rds_db.test2", "u879089"),
    ]
    records: list[tuple[str, str, str, str, str, str, None]] = []
    for index, (request_id, status, comment, dataset, user) in enumerate(examples):
        created_at = (now - timedelta(hours=index * 3)).isoformat()
        records.append((request_id, status, comment, dataset, user, created_at, None))

    rng = random.Random(20261228)
    datasets = [f"rds_db.{name}" for name in ("customers", "orders", "events", "products", "finance")]
    users = [f"u{number}" for number in range(870000, 871000)]
    for index in range(4, count + 1):
        roll = rng.random()
        if roll < 0.58:
            status, comment = STATUSES[0], rng.choice(SUCCESS_COMMENTS)
        elif roll < 0.82:
            status, comment = STATUSES[1], rng.choice(FAILURE_COMMENTS)
        elif roll < 0.92:
            status, comment = STATUSES[2], rng.choice(STUCK_COMMENTS)
        else:
            status, comment = STATUSES[3], "Spark job is still processing the upload"
        created_at = (now - timedelta(minutes=rng.randint(0, 60 * 24 * 90))).isoformat()
        records.append((str(index), status, comment, rng.choice(datasets), rng.choice(users), created_at, None))

    connection.executemany(
        """INSERT INTO requests
        (request_id, status, comments, dataset_name, user, created_at, solution)
        VALUES (?, ?, ?, ?, ?, ?, ?)""",
        records,
    )


# Purpose: Create missing log RAG chunks for all structured request rows.
def _ensure_log_chunks(connection: sqlite3.Connection) -> None:
    """Create missing log RAG chunks for all structured request rows."""
    rows = connection.execute(
        """SELECT r.* FROM requests r
        WHERE NOT EXISTS (
            SELECT 1 FROM rag_chunks c
            WHERE c.request_id = r.request_id AND c.kind = 'log'
        )"""
    ).fetchall()
    for row in rows:
        upsert_log_chunk(connection, dict(row))


# Purpose: Build searchable plain text for one structured request record.
def log_chunk_text(record: dict[str, Any]) -> str:
    """Build searchable plain text for one structured request record."""
    return (
        f"Request ID: {record['request_id']}. Status: {record['status']}. "
        f"Comments: {record['comments']}. Dataset: {record['dataset_name']}. "
        f"User: {record['user']}. Created at: {record['created_at']}."
    )


# Purpose: Insert or update the searchable log chunk for one request.
def upsert_log_chunk(connection: sqlite3.Connection, record: dict[str, Any]) -> None:
    """Insert or update the searchable log chunk for one request."""
    connection.execute(
        """INSERT INTO rag_chunks
        (chunk_id, request_id, kind, content, metadata_json, updated_at)
        VALUES (?, ?, 'log', ?, ?, ?)
        ON CONFLICT(chunk_id) DO UPDATE SET
            content=excluded.content, metadata_json=excluded.metadata_json,
            updated_at=excluded.updated_at""",
        (
            f"log:{record['request_id']}",
            record["request_id"],
            log_chunk_text(record),
            json.dumps(
                {
                    key: record[key]
                    for key in (
                        "status",
                        "comments",
                        "dataset_name",
                        "user",
                        "created_at",
                        "solution",
                    )
                }
            ),
            datetime.now(timezone.utc).isoformat(),
        ),
    )


# Purpose: Return one structured request record, or None when it does not exist.
def get_request(request_id: str, db_path: str | Path | None = None) -> dict[str, Any] | None:
    """Return one structured request record, or None when it does not exist."""
    with database_connection(db_path) as connection:
        row = connection.execute("SELECT * FROM requests WHERE request_id = ?", (request_id,)).fetchone()
        return dict(row) if row else None


# Purpose: Return every request belonging to one exact user ID.
def list_requests_by_user(
    user_id: str,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return every request belonging to one exact user ID."""
    with database_connection(db_path) as connection:
        rows = connection.execute(
            """SELECT * FROM requests
            WHERE user = ?
            ORDER BY CAST(request_id AS INTEGER)""",
            (user_id,),
        ).fetchall()
        return [dict(row) for row in rows]


# Purpose: Return the persisted conversation transcript in chronological order.
def list_conversation_messages(
    db_path: str | Path | None = None,
) -> list[dict[str, str]]:
    """Return the persisted conversation transcript in chronological order."""
    with database_connection(db_path) as connection:
        rows = connection.execute(
            """SELECT role, content FROM conversation_messages
            ORDER BY message_id"""
        ).fetchall()
        return [dict(row) for row in rows]


# Purpose: Append one validated user or assistant message to SQLite.
def append_conversation_message(
    role: str,
    content: str,
    db_path: str | Path | None = None,
) -> None:
    """Append one validated user or assistant message to SQLite."""
    if role not in {"user", "assistant"}:
        raise ValueError("Conversation role must be 'user' or 'assistant'")
    if not content:
        raise ValueError("Conversation message cannot be empty")
    with database_connection(db_path) as connection:
        connection.execute(
            """INSERT INTO conversation_messages (role, content, created_at)
            VALUES (?, ?, ?)""",
            (role, content, datetime.now(timezone.utc).isoformat()),
        )


# Purpose: Delete every persisted conversation message.
def clear_conversation_messages(db_path: str | Path | None = None) -> None:
    """Delete every persisted conversation message."""
    with database_connection(db_path) as connection:
        connection.execute("DELETE FROM conversation_messages")


# Purpose: Count failed requests globally or within one exact dataset.
def count_by_status(
    status: str,
    dataset_name: str | None = None,
    db_path: str | Path | None = None,
    comment_contains: str | None = None,
) -> int:
    """Count requests with a status, optionally filtering by dataset and comments."""
    if status not in STATUSES:
        raise ValueError(f"Unknown request status: {status}")
    with database_connection(db_path) as connection:
        query = "SELECT COUNT(*) FROM requests WHERE status = ?"
        parameters: list[str] = [status]
        if dataset_name:
            query += " AND dataset_name = ?"
            parameters.append(dataset_name)
        if comment_contains:
            query += " AND instr(lower(comments), lower(?)) > 0"
            parameters.append(comment_contains)
        row = connection.execute(query, parameters).fetchone()
        return int(row[0])


def count_failed(
    dataset_name: str | None = None,
    db_path: str | Path | None = None,
    comment_contains: str | None = None,
) -> int:
    """Count failed requests, optionally filtering by dataset and comment text."""
    return count_by_status(
        "SPARK_PROCESS_FAILED",
        dataset_name,
        db_path,
        comment_contains,
    )


# Purpose: Load log and solution RAG chunks with metadata for retrieval.
def list_rag_chunks(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load log and solution RAG chunks with metadata for retrieval."""
    with database_connection(db_path) as connection:
        rows = connection.execute(
            """SELECT chunk_id, request_id, kind, content, metadata_json
            FROM rag_chunks ORDER BY updated_at, chunk_id"""
        ).fetchall()
        return [dict(row) for row in rows]


# Purpose: Persist a verified or generated solution and index it for retrieval.
def save_solution(
    request_id: str,
    solution: str,
    db_path: str | Path | None = None,
) -> None:
    """Persist a verified or generated solution and index it for retrieval."""
    normalized_solution = solution.strip()
    if not normalized_solution:
        raise ValueError("A solution cannot be empty")
    with database_connection(db_path) as connection:
        row = connection.execute("SELECT * FROM requests WHERE request_id = ?", (request_id,)).fetchone()
        if row is None:
            raise LookupError(f"Unknown request ID: {request_id}")
        record = dict(row)
        connection.execute("UPDATE requests SET solution = ? WHERE request_id = ?", (normalized_solution, request_id))
        record["solution"] = normalized_solution
        upsert_log_chunk(connection, record)
        connection.execute(
            """INSERT INTO rag_chunks
            (chunk_id, request_id, kind, content, metadata_json, updated_at)
            VALUES (?, ?, 'solution', ?, ?, ?)
            ON CONFLICT(chunk_id) DO UPDATE SET
                content=excluded.content, metadata_json=excluded.metadata_json,
                updated_at=excluded.updated_at""",
            (
                f"solution:{request_id}",
                request_id,
                f"Solution for request {request_id} ({record['status']}): {normalized_solution}",
                json.dumps(
                    {
                        "status": record["status"],
                        "comments": record["comments"],
                        "dataset_name": record["dataset_name"],
                        "user": record["user"],
                        "created_at": record["created_at"],
                        "solution": normalized_solution,
                    }
                ),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
