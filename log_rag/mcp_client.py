"""Client for calling the local SQLite-backed MCP server over stdio."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from log_rag.database import get_db_path


class MCPDatabaseClient:
    """Small stdio MCP client that starts the local request-database server per call."""

    # Purpose: Configure the SQLite path and MCP server working directory.
    def __init__(self, db_path: str | Path | None = None) -> None:
        """Configure the SQLite path and MCP server working directory."""
        self.db_path = Path(db_path or get_db_path()).resolve()
        self.project_root = Path(__file__).resolve().parents[1]

    # Purpose: Call MCP to retrieve one exact request record.
    def lookup_request(self, request_id: str) -> dict[str, Any] | None:
        """Call MCP to retrieve one exact request record."""
        return asyncio.run(self._call("lookup_request", {"request_id": request_id}))

    # Purpose: Call MCP to retrieve every request for one exact user.
    def lookup_requests_by_user(self, user_id: str) -> list[dict[str, Any]]:
        """Call MCP to retrieve every request for one exact user."""
        result = asyncio.run(
            self._call("lookup_requests_by_user", {"user_id": user_id})
        )
        return result["requests"]

    # Purpose: Call MCP to count failed requests globally or for a dataset.
    def count_failed(
        self,
        dataset_name: str | None = None,
        comment_contains: str | None = None,
    ) -> int:
        """Call MCP to count failed requests with optional exact filters."""
        return self.count_requests(
            "SPARK_PROCESS_FAILED",
            dataset_name,
            comment_contains,
        )

    def count_requests(
        self,
        status: str,
        dataset_name: str | None = None,
        comment_contains: str | None = None,
    ) -> int:
        """Call MCP to count requests with a status and optional filters."""
        result = asyncio.run(
            self._call(
                "count_requests",
                {
                    "status": status,
                    "dataset_name": dataset_name,
                    "comment_contains": comment_contains,
                },
            )
        )
        return int(result["count"])

    # Purpose: Start the MCP stdio server and call one named tool.
    async def _call(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        """Start the MCP stdio server and call one named tool."""
        parameters = StdioServerParameters(
            command=sys.executable,
            args=["-m", "log_rag.mcp_server"],
            env={**os.environ, "REQUESTS_DB_PATH": str(self.db_path)},
            cwd=str(self.project_root),
        )
        async with stdio_client(parameters) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                response = await session.call_tool(tool_name, arguments)
        if response.isError:
            details = "\n".join(
                item.text for item in response.content if hasattr(item, "text")
            )
            raise RuntimeError(f"MCP tool {tool_name} failed: {details}")
        if not response.content:
            return None
        text = response.content[0].text
        if text == "null":
            return None
        try:
            return json.loads(text)
        except json.JSONDecodeError as error:
            raise RuntimeError(f"MCP tool {tool_name} returned invalid JSON") from error
