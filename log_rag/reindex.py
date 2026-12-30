"""Rebuild searchable log chunks from the SQLite request table."""

from __future__ import annotations

import argparse
from pathlib import Path

from log_rag.database import (
    database_connection,
    get_db_path,
    upsert_log_chunk,
)


# Purpose: Refresh every searchable log chunk from its current request row.
def reindex_logs(db_path: str | Path | None = None) -> int:
    """Refresh all log chunks and return the number of requests indexed."""
    with database_connection(db_path) as connection:
        rows = connection.execute(
            "SELECT * FROM requests ORDER BY request_id"
        ).fetchall()
        for row in rows:
            upsert_log_chunk(connection, dict(row))
    return len(rows)


def main() -> None:
    """Run the log reindex command."""
    parser = argparse.ArgumentParser(
        description="Rebuild request-log search chunks from SQLite."
    )
    parser.add_argument(
        "--db",
        help="SQLite database path (defaults to REQUESTS_DB_PATH or data/requests.db).",
    )
    args = parser.parse_args()

    database_path = Path(args.db).resolve() if args.db else get_db_path()
    count = reindex_logs(database_path)
    print(f"Reindexed {count} request logs in {database_path}")
    print("Restart the Streamlit app to reload its search index.")


if __name__ == "__main__":
    main()
