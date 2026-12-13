"""Supabase exporter: writes the caption dataset of ``exporters.dataset`` through ``supabase-py`` (#161).

The same rows as ``exporters.postgres``, moved through the Supabase client's PostgREST interface instead of a
database connection. Needs the ``supabase`` extra, and a project whose ``lens`` schema exists and is exposed to
the API: :func:`migration_sql` is that migration (``supabase/migrations/`` holds it for the local stack).

**A write is one request and one transaction.** The client's table interface runs each request in its own
transaction, so writing a caption through it (asset, caption, its variants, its fragments) could stop half-way.
Instead the migration defines ``lens.write_captions(datasets jsonb)``, and a write is a single ``rpc()`` call to
it: a batch of captions is applied whole or not at all, in one round trip. The function upserts on the primary
keys and replaces each caption's variant and fragment rows, so sending the same batch twice changes nothing.

**Transport failures on a write are retried here.** The client itself retries only reads (GET/HEAD); a timeout
or dropped connection during a write surfaces as an ``httpx.TransportError``. Because the server may or may not
have applied the request, only an idempotent request can be replayed, which is what the function call is.

There are two classes with the same methods: :class:`SupabaseDatasetExporter` for a ``supabase.Client`` and
:class:`AsyncSupabaseDatasetExporter` for a ``supabase.AsyncClient``. Both send the same requests.
"""

from __future__ import annotations

import asyncio
import textwrap
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Iterator, Sequence
from itertools import islice
from typing import Any

from argus_lens.exporters.dataset import (
    CHANGE_TABLE,
    COLUMNS,
    COMMENT_STATEMENTS,
    EMBEDDING_TABLE,
    MATCH_FUNCTION,
    PRIMARY_KEYS,
    SCHEMA,
    SCHEMA_STATEMENTS,
    STALE_EMBEDDINGS_FUNCTION,
    TABLES,
    VECTOR_COMMENT_STATEMENTS,
    VECTOR_STATEMENTS,
    DatasetRows,
    parse_vector,
    rows_to_results,
    upsert_assignment,
    vector_literal,
)
from argus_lens.types import CaptionResult

try:
    import httpx
except ImportError as exc:  # pragma: no cover - exercised only without the extra
    raise ImportError("The Supabase exporter requires: pip install argus-lens[supabase]") from exc

#: Rows per page when reading.
DEFAULT_CHUNK = 500

#: Captions per write request (one transaction each).
DEFAULT_BATCH = 100

#: The database function a write calls.
WRITE_FUNCTION = "write_captions"


def _rows_of(table: str) -> str:
    """SQL for the rows of *table* in the function's ``datasets`` argument, typed as that table's row type."""
    return f"jsonb_populate_recordset(null::{SCHEMA}.{table}, datasets->'{table}')"


def _upsert(table: str) -> str:
    """``INSERT ... ON CONFLICT (pk) DO UPDATE`` of the argument's rows for *table*, every non-key column replaced.

    A column of ``KEPT_WHEN_NULL`` keeps its stored value when the new row leaves it NULL. A table whose columns
    are all part of the primary key (a join or link table) has nothing to assign, so the conflict action is
    ``DO NOTHING`` rather than an empty ``DO UPDATE SET``.
    """
    key = PRIMARY_KEYS[table]
    updates = ", ".join(upsert_assignment(table, c) for c in COLUMNS[table] if c not in key)
    action = f"DO UPDATE SET {updates}" if updates else "DO NOTHING"
    return f"INSERT INTO {SCHEMA}.{table} SELECT * FROM {_rows_of(table)}\n    ON CONFLICT ({', '.join(key)}) {action}"


def _replace_children(table: str) -> tuple[str, str]:
    """Delete the rows of *table* under every caption in the argument, then insert the argument's rows."""
    return (
        f"DELETE FROM {SCHEMA}.{table} child USING {_rows_of('caption')} parent\n"
        "    WHERE child.asset_sha256 = parent.asset_sha256 AND child.version = parent.version",
        f"INSERT INTO {SCHEMA}.{table} SELECT * FROM {_rows_of(table)}",
    )


def _function_sql() -> str:
    """``lens.write_captions``: one call writes a batch of captions in one transaction (see the module note).

    A SQL function with an empty ``search_path``, so every name in it is schema-qualified and a caller's
    ``search_path`` cannot redirect it. It runs with the caller's rights (not SECURITY DEFINER).
    """
    body = [_upsert("asset"), _upsert("caption")]
    for table in ("caption_variant", "caption_fragment"):
        body += _replace_children(table)
    body.append("SELECT jsonb_array_length(datasets->'caption')")
    statements = "".join(f"  {statement};\n" for statement in body)
    return (
        f"CREATE OR REPLACE FUNCTION {SCHEMA}.{WRITE_FUNCTION}(datasets jsonb) RETURNS integer\n"
        f"LANGUAGE sql SET search_path = '' AS $$\n{statements}$$"
    )


# Access for the API roles. Only ``service_role`` (the secret key) may touch the dataset; row level security is
# on with no policies, so the publishable/anon key reads nothing even if a later grant widens access. A new
# function is executable by everyone by default, so that is revoked first.
_ACCESS_STATEMENTS: tuple[str, ...] = (
    f"GRANT USAGE ON SCHEMA {SCHEMA} TO service_role",
    f"GRANT ALL ON ALL TABLES IN SCHEMA {SCHEMA} TO service_role",
    *(f"ALTER TABLE {SCHEMA}.{table} ENABLE ROW LEVEL SECURITY" for table in (*TABLES, CHANGE_TABLE, EMBEDDING_TABLE)),
    # Supabase can also grant EXECUTE to anon and authenticated by default privileges, which revoking from PUBLIC
    # leaves in place, so each function is revoked from those roles by name too.
    f"REVOKE EXECUTE ON FUNCTION {SCHEMA}.{MATCH_FUNCTION}(text, text, integer) FROM PUBLIC, anon, authenticated",
    f"GRANT EXECUTE ON FUNCTION {SCHEMA}.{MATCH_FUNCTION}(text, text, integer) TO service_role",
    # Supabase's MCP server runs read-only SQL as supabase_read_only_user. That role already reads every table
    # (pg_read_all_data), so letting it call the search function exposes nothing new. The agent-query eval found
    # an agent reaching for the function and being refused (#161).
    f"""DO $$
BEGIN
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'supabase_read_only_user') THEN
    GRANT EXECUTE ON FUNCTION {SCHEMA}.{MATCH_FUNCTION}(text, text, integer) TO supabase_read_only_user;
  END IF;
END
$$""",
    f"REVOKE EXECUTE ON FUNCTION {SCHEMA}.{WRITE_FUNCTION}(jsonb) FROM PUBLIC, anon, authenticated",
    # Trigger functions too (a trigger fires without a caller EXECUTE right): every function in the schema is closed
    # to the API roles, and a test derives the list from the SQL.
    f"REVOKE EXECUTE ON FUNCTION {SCHEMA}.record_caption_change() FROM PUBLIC, anon, authenticated",
    f"REVOKE EXECUTE ON FUNCTION {SCHEMA}.{STALE_EMBEDDINGS_FUNCTION}() FROM PUBLIC, anon, authenticated",
    f"GRANT EXECUTE ON FUNCTION {SCHEMA}.{WRITE_FUNCTION}(jsonb) TO service_role",
    # Realtime only announces tables in its publication. ADD TABLE is not repeatable, hence the check.
    f"""DO $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_publication_tables
                 WHERE pubname = 'supabase_realtime' AND schemaname = '{SCHEMA}' AND tablename = '{CHANGE_TABLE}') THEN
    ALTER PUBLICATION supabase_realtime ADD TABLE {SCHEMA}.{CHANGE_TABLE};
  END IF;
END
$$""",
)


def migration_sql() -> str:
    """The SQL migration that creates the ``lens`` schema in a Supabase project and grants the API access.

    The tables are :data:`argus_lens.exporters.dataset.SCHEMA_STATEMENTS`, unchanged, followed by the
    ``write_captions`` function. The schema must also be
    listed in the project's exposed schemas (``api.schemas`` in the local stack's config), and it has to exist
    before the API starts: PostgREST refuses to serve a schema that is listed but missing.
    """
    lines = [
        "-- The lens dataset schema (argus_lens.exporters.dataset) plus access for the Supabase API roles.",
        "-- Generated by argus_lens.exporters.supabase.migration_sql(): change the Python, then regenerate.",
        "",
    ]
    lines += [textwrap.dedent(statement).strip() + ";\n" for statement in SCHEMA_STATEMENTS]
    lines += [_function_sql() + ";\n"]
    # On Supabase extensions live in their own schema, which is on the API roles' search path.
    lines += ["CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA extensions;\n"]
    lines += [textwrap.dedent(statement).strip() + ";\n" for statement in VECTOR_STATEMENTS]
    lines += [statement + ";" for statement in (*COMMENT_STATEMENTS, *VECTOR_COMMENT_STATEMENTS)]
    lines += [""]
    lines += [statement + ";" for statement in _ACCESS_STATEMENTS]
    return "\n".join(lines) + "\n"


def write_payload(batch: Sequence[DatasetRows]) -> dict[str, list[dict[str, Any]]]:
    """The ``datasets`` argument for one call: every row of *batch* by table, one row per primary key.

    A batch can name a key twice (two captions of one asset both carry its asset row; the same caption may be
    listed twice). The later row wins, as it would if the captions were written one after another, and the
    database never sees a key twice in one statement, which an upsert refuses.
    """
    tables: dict[str, dict[tuple[Any, ...], dict[str, Any]]] = {table: {} for table in TABLES}
    for rows in batch:
        caption_key = tuple(rows.caption[column] for column in PRIMARY_KEYS["caption"])
        for table in ("caption_variant", "caption_fragment"):  # an earlier listing of this caption is replaced
            tables[table] = {k: row for k, row in tables[table].items() if k[:2] != caption_key}
        for table, table_rows in rows.as_dict().items():
            for row in table_rows:
                tables[table][tuple(row[column] for column in PRIMARY_KEYS[table])] = row
    return {table: list(keyed.values()) for table, keyed in tables.items()}


def _batches(all_rows: Iterable[DatasetRows], size: int) -> Iterator[list[DatasetRows]]:
    """*all_rows* in lists of up to *size* (``itertools.batched`` needs Python 3.12)."""
    rows = iter(all_rows)
    while batch := list(islice(rows, size)):
        yield batch


def _write_query(client: Any, batch: Sequence[DatasetRows]) -> Any:
    """The client's request builder for writing *batch* (the same call on a sync or an async client)."""
    return client.schema(SCHEMA).rpc(WRITE_FUNCTION, {"datasets": write_payload(batch)})


def _page_query(client: Any, table: str, start: int, size: int) -> Any:
    """One page of *table*, ordered by its primary key so pages neither overlap nor skip."""
    if table not in (*TABLES, EMBEDDING_TABLE):
        raise ValueError(f"Unknown table: {table!r}. Choose from: {', '.join(TABLES)}")
    query = client.schema(SCHEMA).table(table).select("*")
    for column in PRIMARY_KEYS[table]:
        query = query.order(column)
    return query.range(start, start + size - 1)


def _embedding_query(client: Any, rows: Sequence[dict[str, Any]]) -> Any:
    """The request that upserts embedding *rows*. One table, so one request is one transaction."""
    key = ",".join(PRIMARY_KEYS[EMBEDDING_TABLE])
    return client.schema(SCHEMA).table(EMBEDDING_TABLE).upsert(list(rows), on_conflict=key, returning="minimal")


def _nearest_query(client: Any, query: Iterable[float], model: str, k: int) -> Any:
    """The call of the search function for *query*."""
    params = {"query_embedding": vector_literal(query), "match_model": model, "match_count": k}
    return client.schema(SCHEMA).rpc(MATCH_FUNCTION, params)


def _chunks(rows: Iterable[Any], size: int) -> Iterator[list[Any]]:
    """*rows* in lists of up to *size*."""
    rows = iter(rows)
    while chunk := list(islice(rows, size)):
        yield chunk


def _parsed(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Embedding rows with ``embedding`` as floats (the API returns pgvector's text form)."""
    return [{**row, "embedding": parse_vector(row["embedding"])} for row in rows]


def _delay(attempt: int, base_delay: float) -> float:
    """Backoff before retry number *attempt* (0-based), capped at 8 seconds."""
    return min(8.0, base_delay * (2**attempt))


class SupabaseDatasetExporter:
    """Write and re-read caption dataset rows through a synchronous ``supabase.Client``.

    *client* must hold a key allowed to write the ``lens`` schema (the secret / service-role key). A request
    that fails in transport is sent again, up to *attempts* times in all, waiting *base_delay* seconds doubled
    each time. An error the API returns (a constraint, a missing table) is never retried. Writes go *batch*
    captions to a request; reads come *chunk* rows to a page.
    """

    def __init__(
        self,
        client: Any,
        *,
        attempts: int = 3,
        base_delay: float = 0.5,
        chunk: int = DEFAULT_CHUNK,
        batch: int = DEFAULT_BATCH,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if attempts < 1 or chunk < 1 or batch < 1:
            raise ValueError("attempts, chunk and batch must be >= 1")
        self._client = client
        self._attempts = attempts
        self._base_delay = base_delay
        self._chunk = chunk
        self._batch = batch
        self._sleep = sleep

    def _send(self, build: Callable[[], Any]) -> Any:
        """Execute the request *build* returns, replaying it after a transport failure."""
        for attempt in range(self._attempts):
            try:
                return build().execute()
            except httpx.TransportError:
                if attempt == self._attempts - 1:
                    raise
                self._sleep(_delay(attempt, self._base_delay))
        raise AssertionError("unreachable")  # pragma: no cover

    def write(self, rows: DatasetRows) -> None:
        """Write one caption in one transaction, replacing that asset and version if present."""
        self.write_many([rows])

    def write_many(self, all_rows: Iterable[DatasetRows]) -> int:
        """Write every caption, a batch to a request; return how many were written.

        Each batch is one transaction: if the database refuses any row of it, none of that batch is written
        (earlier batches stay).
        """
        written = 0
        for batch in _batches(all_rows, self._batch):
            self._send(lambda batch=batch: _write_query(self._client, batch))
            written += len(batch)
        return written

    def read_rows(self, table: str) -> list[dict[str, Any]]:
        """Every row of *table* as dicts, ordered by its primary key.

        Read a page at a time: the API caps a response (1000 rows by default) without saying so, and an
        unpaged select of a larger table would come back short. The cap applies to a page too, so a page shorter
        than ``chunk`` does not mean the table is done: only an empty page ends the read.
        """
        rows: list[dict[str, Any]] = []
        while True:
            start = len(rows)
            page = self._send(lambda start=start: _page_query(self._client, table, start, self._chunk)).data
            if not page:
                return rows
            rows.extend(page)

    def write_embeddings(self, rows: Iterable[dict[str, Any]]) -> int:
        """Upsert embedding rows (from ``dataset.embedding_row``), ``chunk`` to a request; return how many."""
        written = 0
        for chunk in _chunks(rows, self._chunk):
            self._send(lambda chunk=chunk: _embedding_query(self._client, chunk))
            written += len(chunk)
        return written

    def read_embeddings(self) -> list[dict[str, Any]]:
        """Every embedding row, ordered by key, with ``embedding`` as a list of floats."""
        return _parsed(self.read_rows(EMBEDDING_TABLE))

    def nearest(self, query: Iterable[float], model: str, k: int = 10) -> list[dict[str, Any]]:
        """The *k* captions whose *model* embedding is closest to *query* (cosine distance), closest first."""
        vector = [float(x) for x in query]  # once: a retry must not rebuild from a spent iterator
        return self._send(lambda: _nearest_query(self._client, vector, model, k)).data

    def read_results(self) -> Iterator[tuple[str, int, CaptionResult]]:
        """Yield ``(asset_sha256, version, CaptionResult)`` for every caption, rebuilt from its rows."""
        yield from rows_to_results(self.read_rows("caption"), self.read_rows("caption_variant"))


class AsyncSupabaseDatasetExporter:
    """:class:`SupabaseDatasetExporter` for a ``supabase.AsyncClient``: the same requests, awaited."""

    def __init__(
        self,
        client: Any,
        *,
        attempts: int = 3,
        base_delay: float = 0.5,
        chunk: int = DEFAULT_CHUNK,
        batch: int = DEFAULT_BATCH,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if attempts < 1 or chunk < 1 or batch < 1:
            raise ValueError("attempts, chunk and batch must be >= 1")
        self._client = client
        self._attempts = attempts
        self._base_delay = base_delay
        self._chunk = chunk
        self._batch = batch
        self._sleep = sleep

    async def _send(self, build: Callable[[], Any]) -> Any:
        """Execute the request *build* returns, replaying it after a transport failure."""
        for attempt in range(self._attempts):
            try:
                return await build().execute()
            except httpx.TransportError:
                if attempt == self._attempts - 1:
                    raise
                await self._sleep(_delay(attempt, self._base_delay))
        raise AssertionError("unreachable")  # pragma: no cover

    async def write(self, rows: DatasetRows) -> None:
        """Write one caption in one transaction, replacing that asset and version if present."""
        await self.write_many([rows])

    async def write_many(self, all_rows: Iterable[DatasetRows]) -> int:
        """Write every caption, a batch to a request (one transaction each); return how many were written."""
        written = 0
        for batch in _batches(all_rows, self._batch):
            await self._send(lambda batch=batch: _write_query(self._client, batch))
            written += len(batch)
        return written

    async def read_rows(self, table: str) -> list[dict[str, Any]]:
        """Every row of *table* as dicts, ordered by its primary key, read a page at a time until one is empty."""
        rows: list[dict[str, Any]] = []
        while True:
            start = len(rows)
            response = await self._send(lambda start=start: _page_query(self._client, table, start, self._chunk))
            if not response.data:
                return rows
            rows.extend(response.data)

    async def write_embeddings(self, rows: Iterable[dict[str, Any]]) -> int:
        """Upsert embedding rows (from ``dataset.embedding_row``), ``chunk`` to a request; return how many."""
        written = 0
        for chunk in _chunks(rows, self._chunk):
            await self._send(lambda chunk=chunk: _embedding_query(self._client, chunk))
            written += len(chunk)
        return written

    async def read_embeddings(self) -> list[dict[str, Any]]:
        """Every embedding row, ordered by key, with ``embedding`` as a list of floats."""
        return _parsed(await self.read_rows(EMBEDDING_TABLE))

    async def nearest(self, query: Iterable[float], model: str, k: int = 10) -> list[dict[str, Any]]:
        """The *k* captions whose *model* embedding is closest to *query* (cosine distance), closest first."""
        vector = [float(x) for x in query]  # once: a retry must not rebuild from a spent iterator
        return (await self._send(lambda: _nearest_query(self._client, vector, model, k))).data

    async def read_results(self) -> AsyncIterator[tuple[str, int, CaptionResult]]:
        """Yield ``(asset_sha256, version, CaptionResult)`` for every caption, rebuilt from its rows."""
        captions = await self.read_rows("caption")
        for item in rows_to_results(captions, await self.read_rows("caption_variant")):
            yield item
