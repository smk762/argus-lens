"""The Supabase dataset exporter, sync and async (#161).

The request plan, the migration and the retry logic are tested everywhere, against a fake client. The rest needs
the local Supabase stack (``make supabase-start``) and skips without it:

    LENS_TEST_SUPABASE_URL   the stack's API URL (http://127.0.0.1:54321)
    LENS_TEST_SUPABASE_KEY   its secret key (``supabase status``); a local-stack key, never a hosted project's
    LENS_TEST_PG_URL         the same stack's database URL, for the tests that compare the two write paths

They empty the ``lens`` tables in that stack.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

import pytest

from argus_lens.exporters.dataset import PRIMARY_KEYS, TABLES, result_to_rows
from argus_lens.types import CaptionResult
from tests.test_dataset_export import CORPUS, _all_rows, _dataset

pytest.importorskip("supabase", reason="the supabase extra is not installed")
import httpx  # noqa: E402

from argus_lens.exporters.supabase import (  # noqa: E402
    AsyncSupabaseDatasetExporter,
    Request,
    SupabaseDatasetExporter,
    migration_sql,
    write_plan,
)

MIGRATION = Path(__file__).parent.parent / "supabase" / "migrations" / "20261129000000_lens_dataset.sql"

FLAVOURS = ["sync", "async"]


class _Exporter:
    """One interface over both exporters, so every test runs against each: async calls run to completion."""

    def __init__(self, flavour: str, client: Any, **kwargs: Any) -> None:
        self.flavour = flavour
        self._loop = asyncio.new_event_loop() if flavour == "async" else None
        if flavour == "async":
            kwargs.setdefault("sleep", _no_sleep_async)
            self._exporter: Any = AsyncSupabaseDatasetExporter(client, **kwargs)
        else:
            kwargs.setdefault("sleep", lambda _s: None)
            self._exporter = SupabaseDatasetExporter(client, **kwargs)

    def run(self, value: Any) -> Any:
        """Await *value* on this exporter's loop when it is a coroutine."""
        return self._loop.run_until_complete(value) if self._loop else value

    def write(self, rows: Any) -> None:
        """Write one caption."""
        self.run(self._exporter.write(rows))

    def write_many(self, all_rows: Any) -> int:
        """Write many captions; return the count."""
        return self.run(self._exporter.write_many(all_rows))

    def read_rows(self, table: str) -> list[dict[str, Any]]:
        """Every row of *table*."""
        return self.run(self._exporter.read_rows(table))

    def read_results(self) -> list[tuple[str, int, CaptionResult]]:
        """Every caption, rebuilt."""
        if self._loop is None:
            return list(self._exporter.read_results())

        async def _collect() -> list[tuple[str, int, CaptionResult]]:
            return [item async for item in self._exporter.read_results()]

        return self._loop.run_until_complete(_collect())

    def counts(self) -> dict[str, int]:
        """Row count per table."""
        return {table: len(self.read_rows(table)) for table in TABLES}

    def close(self) -> None:
        """Close the event loop."""
        if self._loop:
            self._loop.close()


async def _no_sleep_async(_seconds: float) -> None:
    """A retry delay that does not wait."""


# --- everywhere: the plan, the migration, retries against a fake client ---


def test_write_plan_orders_parents_first_and_clears_children_before_inserting() -> None:
    """Asset, caption, delete the caption's old children, then the new ones in chunks."""
    rows = _all_rows()[0]
    plan = write_plan(rows, chunk=4)
    assert [(r.kind, r.table) for r in plan[:4]] == [
        ("upsert", "asset"), ("upsert", "caption"), ("delete", "caption_fragment"), ("delete", "caption_variant"),
    ]  # fmt: skip
    key = (("asset_sha256", rows.caption["asset_sha256"]), ("version", 1))
    assert plan[2].match == plan[3].match == key  # a delete never reaches another caption
    inserts = plan[4:]
    assert all(r.kind == "upsert" and len(r.rows) <= 4 for r in inserts)
    assert [row for r in inserts if r.table == "caption_variant" for row in r.rows] == rows.variants
    assert [row for r in inserts if r.table == "caption_fragment" for row in r.rows] == rows.fragments
    assert all(not r.match for r in plan if r.kind == "upsert") and all(r.match for r in plan if r.kind == "delete")


def test_checked_in_migration_is_the_generated_one() -> None:
    """The local stack's migration is exactly what the Python schema generates: they cannot drift."""
    assert MIGRATION.read_text() == migration_sql()
    sql = migration_sql()
    for table in TABLES:
        assert f"CREATE TABLE IF NOT EXISTS lens.{table} (" in sql
        assert f"ALTER TABLE lens.{table} ENABLE ROW LEVEL SECURITY;" in sql
    assert "TO anon" not in sql and "TO authenticated" not in sql  # only the secret key reaches the dataset


class _FakeQuery:
    """Records the call chain; ``execute`` fails in transport for the first *fail* sends of each request."""

    def __init__(self, client: _FakeClient, table: str) -> None:
        self.client, self.table, self.calls = client, table, []

    def __getattr__(self, name: str) -> Any:
        def _call(*args: Any, **kwargs: Any) -> _FakeQuery:
            self.calls.append((name, args, kwargs))
            return self

        return _call

    def _execute(self) -> Any:
        key = repr((self.table, self.calls))
        self.client.sent.append((self.table, self.calls[0][0]))
        seen = self.client.attempts[key] = self.client.attempts.get(key, 0) + 1
        if seen <= self.client.fail:
            raise httpx.ReadTimeout("the response never arrived")
        if self.client.api_error:
            raise self.client.api_error
        return type("Response", (), {"data": []})()

    def execute(self) -> Any:
        """Sync send, or an awaitable one for the async fake."""
        if not self.client.is_async:
            return self._execute()

        async def _send() -> Any:
            return self._execute()

        return _send()


class _FakeClient:
    """Stands in for ``supabase.Client`` / ``AsyncClient``: ``schema(...).table(...)`` and a send log."""

    def __init__(self, *, is_async: bool, fail: int = 0, api_error: Exception | None = None) -> None:
        self.is_async, self.fail, self.api_error = is_async, fail, api_error
        self.sent: list[tuple[str, str]] = []
        self.attempts: dict[str, int] = {}

    def schema(self, name: str) -> _FakeClient:
        """Only the lens schema is ever addressed."""
        assert name == "lens"
        return self

    def table(self, name: str) -> _FakeQuery:
        """A recording query on *name*."""
        return _FakeQuery(self, name)


@pytest.mark.parametrize("flavour", FLAVOURS)
def test_a_transport_failure_is_replayed_and_then_gives_up(flavour: str) -> None:
    """Each request is sent again after a transport failure, up to ``attempts`` sends; then the error surfaces."""
    rows = _all_rows()[0]
    requests = len(write_plan(rows))
    client = _FakeClient(is_async=flavour == "async", fail=2)
    exporter = _Exporter(flavour, client, attempts=3)
    exporter.write(rows)
    assert len(client.sent) == 3 * requests  # two lost sends and one that lands, per request

    client = _FakeClient(is_async=flavour == "async", fail=3)
    exporter = _Exporter(flavour, client, attempts=3)
    with pytest.raises(httpx.ReadTimeout):
        exporter.write(rows)
    assert client.sent == [("asset", "upsert")] * 3  # it stopped at the first request


@pytest.mark.parametrize("flavour", FLAVOURS)
def test_an_api_error_is_not_retried(flavour: str) -> None:
    """An answer from the API (a constraint, a missing table) is final: sending it again cannot help."""
    from postgrest.exceptions import APIError

    client = _FakeClient(is_async=flavour == "async", api_error=APIError({"code": "23503", "message": "fk"}))
    with pytest.raises(APIError):
        _Exporter(flavour, client, attempts=3).write(_all_rows()[0])
    assert client.sent == [("asset", "upsert")]


def test_bad_settings_and_unknown_tables_are_refused() -> None:
    """Zero attempts or a zero chunk is a mistake, and a table name outside the schema never reaches the API."""
    with pytest.raises(ValueError, match="attempts and chunk"):
        SupabaseDatasetExporter(object(), attempts=0)
    with pytest.raises(ValueError, match="attempts and chunk"):
        AsyncSupabaseDatasetExporter(object(), chunk=0)
    with pytest.raises(ValueError, match="Unknown table"):
        SupabaseDatasetExporter(_FakeClient(is_async=False)).read_rows("auth.users")
    assert Request("delete", "caption_variant").rows == ()


# --- the local stack ---

URL, KEY, PG_URL = (os.environ.get(f"LENS_TEST_{name}") for name in ("SUPABASE_URL", "SUPABASE_KEY", "PG_URL"))
needs_stack = pytest.mark.skipif(not (URL and KEY), reason="set LENS_TEST_SUPABASE_URL and _KEY (local stack)")
needs_pg = pytest.mark.skipif(not (URL and KEY and PG_URL), reason="also set LENS_TEST_PG_URL (the stack's database)")


class _DropFirstResponse(httpx.BaseTransport, httpx.AsyncBaseTransport):
    """Delivers every write to the server, then loses the first response to each one.

    This is the case a retry must survive: the server applied the request and the client never heard.
    """

    def __init__(self) -> None:
        self.sync, self.asynchronous = httpx.HTTPTransport(), httpx.AsyncHTTPTransport()
        self.seen: set[tuple[str, str, bytes]] = set()
        self.dropped = 0

    def _drop(self, request: httpx.Request) -> bool:
        key = (request.method, str(request.url), request.content)
        if request.method == "GET" or key in self.seen:
            return False
        self.seen.add(key)
        self.dropped += 1
        return True

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        """Forward, then drop the response the first time this write is seen."""
        response = self.sync.handle_request(request)
        if self._drop(request):
            response.read()
            response.close()
            raise httpx.ReadError("connection lost after the server answered")
        return response

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        """Forward, then drop the response the first time this write is seen."""
        response = await self.asynchronous.handle_async_request(request)
        if self._drop(request):
            await response.aread()
            await response.aclose()
            raise httpx.ReadError("connection lost after the server answered")
        return response


def _make(flavour: str, transport: Any = None, **kwargs: Any) -> _Exporter:
    """An exporter of *flavour* on the local stack, optionally through a custom transport."""
    import supabase

    if flavour == "sync":
        options = supabase.ClientOptions(httpx_client=httpx.Client(transport=transport) if transport else None)
        return _Exporter(flavour, supabase.create_client(URL, KEY, options=options), **kwargs)
    exporter = _Exporter(flavour, None, **kwargs)
    http = httpx.AsyncClient(transport=transport) if transport else None
    options = supabase.AsyncClientOptions(httpx_client=http)
    exporter._exporter._client = exporter.run(supabase.acreate_client(URL, KEY, options=options))
    return exporter


@pytest.fixture(params=FLAVOURS)
def stack(request):
    """An exporter of each flavour on an emptied local stack; emptied again afterwards."""
    exporter = _make(request.param)
    _empty(exporter)
    yield exporter
    _empty(exporter)
    exporter.close()


def _empty(exporter: _Exporter) -> None:
    """Delete every asset; captions, variants and fragments go with them (ON DELETE CASCADE)."""
    client = exporter._exporter._client
    exporter.run(client.schema("lens").table("asset").delete(returning="minimal").neq("sha256", "").execute())


@needs_stack
def test_stack_round_trip_matches_the_source_results(stack) -> None:
    """Export -> re-read through the client gives back every source CaptionResult."""
    dataset = _dataset()
    assert stack.write_many(_all_rows()) == len(dataset)
    read = {sha: result for sha, version, result in stack.read_results() if version == 1}
    assert read == {asset.sha256: result for asset, result in dataset}


@needs_stack
def test_stack_reads_every_row_across_pages(stack) -> None:
    """A page smaller than the table still returns every row once, in key order."""
    stack.write_many(_all_rows())
    paged = _make(stack.flavour, chunk=7)
    for table in TABLES:
        rows = paged.read_rows(table)
        assert rows == stack.read_rows(table)
        keys = [tuple(row[k] for k in PRIMARY_KEYS[table]) for row in rows]
        assert keys == sorted(set(keys))
    assert len(paged.read_rows("caption_variant")) == 9 * len(CORPUS)
    paged.close()


@needs_stack
def test_stack_replayed_writes_leave_the_row_counts_unchanged(stack) -> None:
    """Every write is delivered and its response lost, so each is sent twice: nothing is duplicated."""
    stack.write_many(_all_rows())
    counts, content = stack.counts(), {t: stack.read_rows(t) for t in TABLES}
    _empty(stack)

    transport = _DropFirstResponse()
    flaky = _make(stack.flavour, transport)
    flaky.write_many(_all_rows())  # first sends: all applied, all "lost", all replayed
    assert transport.dropped >= 6 * len(CORPUS)
    assert stack.counts() == counts and {t: stack.read_rows(t) for t in TABLES} == content
    flaky.write_many(_all_rows())  # and a whole second export on top
    assert stack.counts() == counts
    flaky.close()


@needs_stack
def test_stack_rewrite_replaces_one_version_and_leaves_the_others(stack) -> None:
    """A changed caption replaces its rows, with no stale variant or fragment; another version is untouched."""
    asset, result = _dataset()[0]
    stack.write(result_to_rows(asset, result, version=1))
    stack.write(result_to_rows(asset, result, version=2))
    smaller = CaptionResult(
        final_caption="a beach", caption_variants={"identity": "a beach"}, backend_name="wd14",
        metadata={"buckets": {"tags": {"setting": ["beach"]}, "prose": {}}},
    )  # fmt: skip
    stack.write(result_to_rows(asset, smaller, version=1))
    assert {version: r for _, version, r in stack.read_results()} == {1: smaller, 2: result}
    assert [r["fragment"] for r in stack.read_rows("caption_fragment") if r["version"] == 1] == ["beach"]


@needs_stack
def test_stack_api_error_names_the_constraint(stack) -> None:
    """A row the database refuses surfaces as the client's APIError with the Postgres code, and is not retried."""
    from postgrest.exceptions import APIError

    rows = result_to_rows(*_dataset()[0])
    rows.fragments[0]["source"] = "neither"
    with pytest.raises(APIError) as caught:
        stack.write(rows)
    assert caught.value.code == "23514"  # check_violation
    # Not atomic: the asset, caption and variants went in before the fragment was refused.
    assert stack.counts() == {"asset": 1, "caption": 1, "caption_variant": 9, "caption_fragment": 0}
    stack.write(result_to_rows(*_dataset()[0]))  # writing it again repairs it
    assert stack.counts()["caption_fragment"] > 0


@needs_pg
def test_stack_and_plain_postgres_paths_agree(stack) -> None:
    """The same dataset written by either path reads back identically through either path."""
    from argus_lens.exporters.postgres import PostgresDatasetExporter

    with PostgresDatasetExporter(PG_URL) as plain:
        stack.write_many(_all_rows())
        via_client = {t: stack.read_rows(t) for t in TABLES}
        assert {t: plain.read_rows(t) for t in TABLES} == via_client  # client wrote, psycopg reads the same
        _empty(stack)
        plain.write_many(_all_rows())
        assert {t: stack.read_rows(t) for t in TABLES} == via_client  # psycopg wrote, the client reads the same
        assert list(plain.read_results()) == stack.read_results()
