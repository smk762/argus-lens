"""A minimal client for the local Supabase stack's MCP endpoint (#161).

The stack serves MCP over plain HTTP at ``<API_URL>/mcp`` (when Studio is running; see ``make
supabase-start-mcp``). The endpoint is stateless and answers each JSON-RPC request with one JSON body, so this
needs nothing more than ``httpx``.

The eval only ever connects with ``read_only=true&features=database``. In that mode the server offers
``list_tables``, ``list_extensions``, ``list_migrations`` and ``execute_sql``, and runs SQL as
``supabase_read_only_user`` inside a read-only transaction: a write fails in Postgres and never runs.
"""

from __future__ import annotations

import json
import re
from typing import Any

import httpx

READ_ONLY_QUERY = "read_only=true&features=database"

#: What Postgres or the server says when a statement tried to write.
WRITE_REFUSED = re.compile(r"read-only transaction|permission denied|must be owner", re.IGNORECASE)

# The notice names the tag once in a sentence before the block itself, so match the tag that starts a line.
_DATA = re.compile(r"^<untrusted-data-([0-9a-f-]+)>\n(.*?)\n</untrusted-data-\1>", re.DOTALL | re.MULTILINE)


class McpError(RuntimeError):
    """The server answered a request with a JSON-RPC error."""


class McpClient:
    """Calls to one MCP endpoint. *url* is the stack's ``MCP_URL``; the read-only query string is always added."""

    def __init__(self, url: str, *, timeout: float = 60.0) -> None:
        self.url = f"{url.split('?')[0]}?{READ_ONLY_QUERY}"
        self._http = httpx.Client(timeout=timeout)
        self._id = 0

    def _request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Send one JSON-RPC request and return its ``result``."""
        self._id += 1
        body = {"jsonrpc": "2.0", "id": self._id, "method": method, "params": params or {}}
        headers = {"accept": "application/json, text/event-stream"}
        response = self._http.post(self.url, json=body, headers=headers)
        response.raise_for_status()
        answer = response.json()
        if "error" in answer:
            raise McpError(json.dumps(answer["error"]))
        return answer["result"]

    def tools(self) -> list[dict[str, Any]]:
        """The server's tool definitions, exactly as it lists them."""
        return self._request("tools/list")["tools"]

    def call(self, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        """Call a tool. Returns its text and whether the server marked the result an error."""
        result = self._request("tools/call", {"name": name, "arguments": arguments})
        text = "\n".join(part.get("text", "") for part in result.get("content", []) if part.get("type") == "text")
        return text, bool(result.get("isError"))

    def sql(self, query: str) -> list[dict[str, Any]]:
        """Run *query* through ``execute_sql`` and return its rows. Raises :class:`McpError` on an SQL error."""
        text, is_error = self.call("execute_sql", {"query": query})
        if is_error:
            raise McpError(text)
        return rows_of(text)

    def close(self) -> None:
        """Close the HTTP connection."""
        self._http.close()


def rows_of(text: str) -> list[dict[str, Any]]:
    """The rows inside an ``execute_sql`` result, which wraps them in an untrusted-data notice."""
    payload = json.loads(text)
    match = _DATA.search(payload["result"] if isinstance(payload, dict) and "result" in payload else text)
    if not match:
        raise McpError(f"No rows found in the tool result: {text[:200]}")
    return json.loads(match.group(2))
