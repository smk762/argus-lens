"""The Supabase dataset exporter, sync and async (#161).

The write payload, the migration and the retry logic are tested everywhere, against a fake client. The rest needs
the local Supabase stack (``make supabase-start``) and skips without it:

    LENS_TEST_SUPABASE_URL   the stack's API URL (http://127.0.0.1:54321)
    LENS_TEST_SUPABASE_KEY   its secret key (``supabase status``); a local-stack key, never a hosted project's
    LENS_TEST_PG_URL         the same stack's database URL, for the tests that compare the two write paths

They empty the ``lens`` tables in that stack.
"""

from __future__ import annotations

import asyncio
import os
import re
from pathlib import Path
from typing import Any

import pytest

from argus_lens.exporters.dataset import COLUMNS, PRIMARY_KEYS, TABLES, result_to_rows
from argus_lens.types import CaptionResult
from tests.test_dataset_export import CORPUS, _all_rows, _dataset

pytest.importorskip("supabase", reason="the supabase extra is not installed")
import httpx  # noqa: E402

from argus_lens.exporters.supabase import (  # noqa: E402
    AsyncSupabaseDatasetExporter,
    SupabaseDatasetExporter,
    migration_sql,
    write_payload,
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


# --- everywhere: the payload, the migration, retries against a fake client ---


def test_cleanup_refuses_a_hosted_project_and_names_only_local_hashes() -> None:
    """The stack fixture must not delete every asset, and must not run against a hosted project."""
    with pytest.raises(RuntimeError, match="local stack"):
        _require_local_stack("https://abc.supabase.co")
    _require_local_stack("http://127.0.0.1:54321")
    assert [asset.sha256 for asset, _ in _dataset()]


def test_a_plain_create_function_is_still_required_to_be_revoked() -> None:
    """``CREATE FUNCTION`` without ``OR REPLACE`` is still a function the migration must revoke."""
    sql = "CREATE FUNCTION lens.example(datasets jsonb) LANGUAGE sql AS $$ SELECT 1 $$;"
    created = re.findall(r"CREATE (?:OR REPLACE )?FUNCTION (lens\.\w+)\(([^)]*)\)", sql)
    assert created == [("lens.example", "datasets jsonb")]
    assert re.findall(r"CREATE OR REPLACE FUNCTION (lens\.\w+)\(([^)]*)\)", sql) == []


def test_columns_are_the_keys_of_the_rows_a_caption_becomes() -> None:
    """The column lists the function's SQL is built from are exactly what ``result_to_rows`` produces."""
    for table, rows in _all_rows()[0].as_dict().items():
        assert rows and all(tuple(row) == COLUMNS[table] for row in rows), table
        assert set(PRIMARY_KEYS[table]) <= set(COLUMNS[table])


def test_write_payload_holds_every_row_once_per_primary_key() -> None:
    """A batch becomes rows by table; a key named twice keeps the later row, and a relisted caption is replaced."""
    all_rows = _all_rows()
    payload = write_payload(all_rows)
    assert list(payload) == list(TABLES)
    for table in TABLES:
        assert payload[table] == [row for rows in all_rows for row in rows.as_dict()[table]]

    asset, result = _dataset()[0]
    smaller = CaptionResult(final_caption="a beach", caption_variants={"identity": "a beach"}, backend_name="wd14")
    first, second = result_to_rows(asset, result, version=1), result_to_rows(asset, result, version=2)
    relisted = result_to_rows(asset, smaller, version=1)
    payload = write_payload([first, second, relisted])
    assert payload["asset"] == [relisted.asset]  # one asset row, not three
    assert [row["final_caption"] for row in payload["caption"]] == ["a beach", second.caption["final_caption"]]
    assert [row for row in payload["caption_variant"] if row["version"] == 1] == relisted.variants  # none of first's
    assert [row for row in payload["caption_variant"] if row["version"] == 2] == second.variants
    assert [row for row in payload["caption_fragment"] if row["version"] == 1] == relisted.fragments


def test_checked_in_migration_is_the_generated_one() -> None:
    """The local stack's migration is exactly what the Python schema generates: they cannot drift."""
    assert MIGRATION.read_text() == migration_sql()
    sql = migration_sql()
    for table in TABLES:
        assert f"CREATE TABLE IF NOT EXISTS lens.{table} (" in sql
        assert f"ALTER TABLE lens.{table} ENABLE ROW LEVEL SECURITY;" in sql
    # Only the secret key reaches the dataset: no policy at all (RLS with none denies every other role), and every
    # GRANT names only the roles below. A default privilege can grant EXECUTE to anon and authenticated with no
    # GRANT in this file, so each function is also revoked from them by name (pack 8a3a475c18); what the database
    # actually grants is checked on the stack (test_stack_anon_and_authenticated_cannot_reach_the_dataset).
    assert "CREATE POLICY" not in sql.upper()
    for grantee in re.findall(r"\bGRANT\b[^;]*?\bTO\b([^;]*);", sql, flags=re.IGNORECASE):
        assert {r.strip().lower() for r in grantee.split(",")} <= {"service_role", "supabase_read_only_user"}, grantee
    assert "CREATE OR REPLACE FUNCTION lens.write_captions(datasets jsonb)" in sql
    assert "ALTER TABLE lens.caption_change ENABLE ROW LEVEL SECURITY;" in sql
    assert "ALTER PUBLICATION supabase_realtime ADD TABLE lens.caption_change;" in sql
    assert "CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA extensions;" in sql
    assert "ALTER TABLE lens.caption_embedding ENABLE ROW LEVEL SECURITY;" in sql
    # Every function the migration creates, found in the SQL itself, is revoked from the API roles.
    created = re.findall(r"CREATE (?:OR REPLACE )?FUNCTION (lens\.\w+)\(([^)]*)\)", sql)
    assert len(created) >= 4, created
    for name, args in created:
        types = ", ".join(arg.split()[1] for arg in args.split(",") if arg.strip())
        revoke = f"REVOKE EXECUTE ON FUNCTION {name}({types}) FROM PUBLIC, anon, authenticated;"
        assert revoke in sql, name
    # A rewrite that does not carry the asset's thumbnail keeps the stored one (pack 86602a2199).
    assert "thumbnail_key = COALESCE(EXCLUDED.thumbnail_key, lens.asset.thumbnail_key)" in sql
    _functions_are_locked_down(sql)


_SQL_OPAQUE = re.compile(
    r"--[^\n]*|/\*.*?\*/"  # comments
    r"|(?P<string>\b[eE]'(?:[^'\\]|\\.|'')*'|'(?:[^']|'')*'|\$(?P<tag>[A-Za-z_]\w*|)\$.*?\$(?P=tag)\$)"
    r'|(?P<name>"(?:[^"]|"")*")',
    flags=re.DOTALL,
)


def _sql_options(sql: str) -> str:
    """*sql* with comments blanked and each string or function body cut to ``''``, so a match is real syntax."""
    return _SQL_OPAQUE.sub(lambda m: m["name"] or ("''" if m["string"] else " "), sql)


def _functions_are_locked_down(sql: str) -> None:
    """Every function is invoker-rights, in any capitalisation, and sets its own search_path to a fixed value.

    The options may stand before or after the body, and ``TO`` is ``=``. ``SET search_path = DEFAULT`` pins nothing:
    it takes the role's or the database's path. A comment or a string that reads like the clause isn't one.

    PostgreSQL accepts ``security definer``. A check for the uppercase spelling alone lets that through.
    One ``SET search_path`` anywhere in the file does not cover a function that omits it.
    """
    assert not re.search(r"\bSECURITY\s+DEFINER\b", sql, flags=re.IGNORECASE)
    # One statement per function, from its CREATE to the ``;`` that ends it: what a later function sets can't stand in
    # for a missing clause.
    create = r"\bCREATE\s+(?:OR\s+REPLACE\s+)?FUNCTION\b"
    statements = [chunk.partition(";")[0] for chunk in re.split(create, _sql_options(sql), flags=re.IGNORECASE)[1:]]
    assert len(statements) >= 4, statements
    # A function created inside a string (a DO block, say) would be cut away with it, unchecked.
    for opaque in _SQL_OPAQUE.finditer(sql):
        assert not (opaque["string"] and re.search(create, opaque["string"], flags=re.IGNORECASE)), opaque[0][:160]
    for statement in statements:
        assert re.search(r"\bAS\s+''", statement, flags=re.IGNORECASE), f"no function body found in: {statement[:160]}"
        values = re.findall(r"\bSET\s+search_path\s*(?:=|\bTO\b)\s*([^\s,]+)", statement, flags=re.IGNORECASE)
        assert values and all(value.upper() != "DEFAULT" for value in values), statement[:160]


def test_definer_guard_rejects_any_capitalisation() -> None:
    """``security definer`` is the same privilege as ``SECURITY DEFINER`` and must fail the guard."""
    compliant = "\n".join(
        [
            "CREATE OR REPLACE FUNCTION lens.f() LANGUAGE sql SET search_path = '' AS $$ SELECT 1 $$;",
            "CREATE OR REPLACE FUNCTION lens.g() LANGUAGE sql SET search_path = '' AS $$ SELECT 1 $$;",
            "CREATE OR REPLACE FUNCTION lens.h() LANGUAGE sql SET search_path = '' AS $$ SELECT 1 $$;",
            "CREATE OR REPLACE FUNCTION lens.i() LANGUAGE sql SET search_path = '' AS $$ SELECT 1 $$;",
        ]
    )
    _functions_are_locked_down(compliant)

    for definer in ("security definer", "Security Definer"):
        sneaky = "\n".join(
            [
                f"CREATE OR REPLACE FUNCTION lens.f() LANGUAGE sql {definer} SET search_path = '' AS $$ SELECT 1 $$;",
                "CREATE OR REPLACE FUNCTION lens.g() LANGUAGE sql SET search_path = '' AS $$ SELECT 1 $$;",
                "CREATE OR REPLACE FUNCTION lens.h() LANGUAGE sql SET search_path = '' AS $$ SELECT 1 $$;",
                "CREATE OR REPLACE FUNCTION lens.i() LANGUAGE sql SET search_path = '' AS $$ SELECT 1 $$;",
            ]
        )
        with pytest.raises(AssertionError):
            _functions_are_locked_down(sneaky)

    missing_search_path = "\n".join(
        [
            "CREATE OR REPLACE FUNCTION lens.f() LANGUAGE sql SET search_path = '' AS $$ SELECT 1 $$;",
            "CREATE OR REPLACE FUNCTION lens.g() LANGUAGE sql SET search_path = '' AS $$ SELECT 1 $$;",
            "CREATE OR REPLACE FUNCTION lens.h() LANGUAGE sql SET search_path = '' AS $$ SELECT 1 $$;",
            "CREATE OR REPLACE FUNCTION lens.i() LANGUAGE sql AS $$ SELECT 1 $$;",
        ]
    )
    with pytest.raises(AssertionError):
        _functions_are_locked_down(missing_search_path)


@pytest.mark.parametrize("definer", ["SECURITY\nDEFINER", "security\t definer", "Security  Definer"])
def test_definer_guard_rejects_whitespace_variants(definer: str) -> None:
    """Any whitespace between SECURITY and DEFINER is rejected just like a single space."""
    sql = "\n".join(
        [
            f"CREATE OR REPLACE FUNCTION lens.f() LANGUAGE sql {definer} SET search_path = '' AS $$ SELECT 1 $$;",
            "CREATE OR REPLACE FUNCTION lens.g() LANGUAGE sql SET search_path = '' AS $$ SELECT 1 $$;",
            "CREATE OR REPLACE FUNCTION lens.h() LANGUAGE sql SET search_path = '' AS $$ SELECT 1 $$;",
            "CREATE OR REPLACE FUNCTION lens.i() LANGUAGE sql SET search_path = '' AS $$ SELECT 1 $$;",
        ]
    )
    with pytest.raises(AssertionError):
        _functions_are_locked_down(sql)


@pytest.mark.parametrize("body", ["AS 'SELECT 1'", "AS $body$ SELECT 1 $body$", "AS $f1$ SELECT 1 $f1$"])
def test_search_path_guard_checks_each_function_on_its_own(body: str) -> None:
    """A function whose body is not ``$$``-quoted and that sets no ``search_path`` must fail the guard, though the
    next function sets one: the old pattern ran on to that function's ``AS $$`` and passed
    (audit pack-argus-lens-1316cda036)."""
    ok = "CREATE OR REPLACE FUNCTION lens.{name}() RETURNS int LANGUAGE sql SET search_path = '' AS $$ SELECT 1 $$;"
    unset = f"CREATE OR REPLACE FUNCTION lens.unset() RETURNS int LANGUAGE sql {body};"
    with pytest.raises(AssertionError):
        _functions_are_locked_down("\n".join([unset, *(ok.format(name=n) for n in "abcd")]))
    # The same body with its own search_path passes, however it is quoted.
    covered = unset.replace("LANGUAGE sql", "LANGUAGE sql SET search_path = ''")
    _functions_are_locked_down("\n".join([covered, *(ok.format(name=n) for n in "abcd")]))


@pytest.mark.parametrize(
    ("function", "pinned"),
    [
        ("f() LANGUAGE sql SET search_path TO '' AS $$ SELECT 1 $$", True),
        ("f() LANGUAGE sql AS $$ SELECT 1 $$ SET search_path = ''", True),
        ("f() LANGUAGE sql AS 'SELECT 1; SELECT 2' SET search_path TO extensions, public", True),
        ("f() LANGUAGE sql SET search_path = DEFAULT AS $$ SELECT 1 $$", False),
        ("f() LANGUAGE sql set search_path to default AS $$ SELECT 1 $$", False),
        ("f() LANGUAGE sql -- SET search_path = ''\nAS $$ SELECT 1 $$", False),
        ("f() LANGUAGE sql /* SET search_path = '' */ AS $$ SELECT 1 $$", False),
        ("f(a text DEFAULT 'SET search_path = x') LANGUAGE sql AS $$ SELECT 1 $$", False),
        ("f() LANGUAGE sql AS $$ SET search_path = '' $$", False),
        ("f() LANGUAGE sql AS $a$ SELECT $$ x $$ $a$", False),
    ],
)
def test_search_path_guard_wants_a_clause_that_pins(function: str, pinned: bool) -> None:
    """``TO`` and a clause after the body count; ``DEFAULT``, a comment, a string and the body itself don't
    (audit pack-argus-lens-6f7d0d22b2)."""
    ok = "CREATE FUNCTION lens.{name}() RETURNS int LANGUAGE sql SET search_path = '' AS $$ SELECT 1 $$;"
    sql = "\n".join([f"CREATE FUNCTION lens.{function};", *(ok.format(name=n) for n in "abcd")])
    if pinned:
        _functions_are_locked_down(sql)
    else:
        with pytest.raises(AssertionError):
            _functions_are_locked_down(sql)


def test_search_path_guard_refuses_a_function_created_inside_a_string() -> None:
    """A DO block's body is one string: a function it creates can't be checked, so it fails rather than pass unseen."""
    ok = "CREATE FUNCTION lens.{name}() RETURNS int LANGUAGE sql SET search_path = '' AS $$ SELECT 1 $$;"
    block = "DO $do$ BEGIN CREATE FUNCTION lens.f() RETURNS int LANGUAGE sql AS $$ SELECT 1 $$; END $do$;"
    with pytest.raises(AssertionError):
        _functions_are_locked_down("\n".join([block, *(ok.format(name=n) for n in "abcd")]))


def test_search_path_guard_refuses_a_function_with_no_body_it_can_find() -> None:
    """A header the guard can't find the end of is a failure, not a function skipped."""
    ok = "CREATE OR REPLACE FUNCTION lens.{name}() RETURNS int LANGUAGE sql SET search_path = '' AS $$ SELECT 1 $$;"
    odd = "CREATE OR REPLACE FUNCTION lens.odd() RETURNS int LANGUAGE sql SET search_path = '' RETURN 1;"
    with pytest.raises(AssertionError, match="no function body"):
        _functions_are_locked_down("\n".join([odd, *(ok.format(name=n) for n in "abcd")]))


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
    """Stands in for ``supabase.Client`` / ``AsyncClient``: ``schema(...).table(...)``, ``rpc`` and a send log."""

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

    def rpc(self, function: str, params: dict[str, Any]) -> _FakeQuery:
        """A recording call of *function*."""
        query = _FakeQuery(self, function)
        query.calls.append(("rpc", (params,), {}))
        return query


@pytest.mark.parametrize("flavour", FLAVOURS)
def test_a_write_is_one_function_call_per_batch(flavour: str) -> None:
    """Captions go ``batch`` to a request, each a single call of the write function."""
    client = _FakeClient(is_async=flavour == "async")
    assert _Exporter(flavour, client, batch=4).write_many(_all_rows()) == len(CORPUS)
    assert client.sent == [("write_captions", "rpc")] * -(-len(CORPUS) // 4)
    client = _FakeClient(is_async=flavour == "async")
    _Exporter(flavour, client).write(_all_rows()[0])
    assert client.sent == [("write_captions", "rpc")]
    assert _Exporter(flavour, client).write_many([]) == 0 and len(client.sent) == 1  # nothing to write, no request


@pytest.mark.parametrize("flavour", FLAVOURS)
def test_a_transport_failure_is_replayed_and_then_gives_up(flavour: str) -> None:
    """A request is sent again after a transport failure, up to ``attempts`` sends; then the error surfaces."""
    rows = _all_rows()[0]
    client = _FakeClient(is_async=flavour == "async", fail=2)
    _Exporter(flavour, client, attempts=3).write(rows)
    assert len(client.sent) == 3  # two lost sends and one that lands

    client = _FakeClient(is_async=flavour == "async", fail=3)
    with pytest.raises(httpx.ReadTimeout):
        _Exporter(flavour, client, attempts=3, batch=1).write_many(_all_rows())
    assert len(client.sent) == 3  # it stopped at the first batch


@pytest.mark.parametrize("flavour", FLAVOURS)
def test_a_replayed_nearest_sends_the_same_vector_from_a_one_shot_iterator(flavour: str) -> None:
    """A retried search resends the whole query vector, even when the caller passed a generator."""
    client = _FakeClient(is_async=flavour == "async", fail=1)
    sent: list[str] = []
    rpc = client.rpc
    client.rpc = lambda function, params: (sent.append(params["query_embedding"]), rpc(function, params))[1]
    exporter = _Exporter(flavour, client, attempts=3)
    exporter.run(exporter._exporter.nearest((x for x in (0.5, 0.25)), "clip", 3))
    assert len(sent) == 2 and sent[0] == sent[1] and "0.5" in sent[1]


@pytest.mark.parametrize("flavour", FLAVOURS)
def test_an_api_error_is_not_retried(flavour: str) -> None:
    """An answer from the API (a constraint, a missing table) is final: sending it again cannot help."""
    from postgrest.exceptions import APIError

    client = _FakeClient(is_async=flavour == "async", api_error=APIError({"code": "23503", "message": "fk"}))
    with pytest.raises(APIError):
        _Exporter(flavour, client, attempts=3).write(_all_rows()[0])
    assert client.sent == [("write_captions", "rpc")]


class _CappedClient(_FakeClient):
    """A table of *total* rows served like PostgREST: a range is answered with at most *cap* rows."""

    def __init__(self, *, is_async: bool, total: int, cap: int) -> None:
        super().__init__(is_async=is_async)
        self.rows = [{"sha256": f"{n:064x}"} for n in range(total)]
        self.cap = cap

    def table(self, name: str) -> _FakeQuery:
        """A query that answers its ``range`` from :attr:`rows`, capped."""
        query = _FakeQuery(self, name)
        client = self

        def _execute() -> Any:
            client.sent.append((name, "select"))
            start, end = next(args for call, args, _ in query.calls if call == "range")
            return type("Response", (), {"data": client.rows[start : min(end + 1, start + client.cap)]})()

        query._execute = _execute  # type: ignore[method-assign]
        return query


@pytest.mark.parametrize("flavour", FLAVOURS)
def test_a_page_cut_short_by_the_server_cap_does_not_end_the_read(flavour: str) -> None:
    """With ``chunk`` above the server's max-rows, a 1000-row page is not the last one."""
    client = _CappedClient(is_async=flavour == "async", total=2500, cap=1000)
    assert len(_Exporter(flavour, client, chunk=5000).read_rows("asset")) == 2500


def test_bad_settings_and_unknown_tables_are_refused() -> None:
    """Zero attempts, chunk or batch is a mistake, and a table name outside the schema never reaches the API."""
    with pytest.raises(ValueError, match="attempts, chunk and batch"):
        SupabaseDatasetExporter(object(), attempts=0)
    with pytest.raises(ValueError, match="attempts, chunk and batch"):
        AsyncSupabaseDatasetExporter(object(), chunk=0)
    with pytest.raises(ValueError, match="attempts, chunk and batch"):
        SupabaseDatasetExporter(object(), batch=0)
    with pytest.raises(ValueError, match="Unknown table"):
        SupabaseDatasetExporter(_FakeClient(is_async=False)).read_rows("auth.users")


# --- the local stack ---

URL, KEY, PG_URL = (os.environ.get(f"LENS_TEST_{name}") for name in ("SUPABASE_URL", "SUPABASE_KEY", "PG_URL"))
ANON_KEY = os.environ.get("LENS_TEST_SUPABASE_ANON_KEY")
needs_stack = pytest.mark.skipif(not (URL and KEY), reason="set LENS_TEST_SUPABASE_URL and _KEY (local stack)")
needs_pg = pytest.mark.skipif(not (URL and KEY and PG_URL), reason="also set LENS_TEST_PG_URL (the stack's database)")


class _DropFirstResponse(httpx.BaseTransport, httpx.AsyncBaseTransport):
    """Delivers every write to the server, then loses the first response to each one.

    This is the case a retry must survive: the server applied the request and the client never heard. A write is
    dropped, its retry (the next send of the same request) gets through, and a later send of that request is a new
    write, dropped again.

    That pairing holds only while every dropped write is retried. One that never is stays in ``awaiting_retry``,
    and the next identical request (for an upload: any write to that URL) would be taken for its retry and let
    through, so a test would pass without the loss it is about. Call :meth:`settle` after each logical write: it
    fails when a dropped write is still waiting, and forgets it so later writes are dropped again.
    """

    def __init__(self) -> None:
        self.sync, self.asynchronous = httpx.HTTPTransport(), httpx.AsyncHTTPTransport()
        self.awaiting_retry: set[tuple[str, str, bytes]] = set()
        self.dropped = 0

    def _drop(self, request: httpx.Request) -> bool:
        # Only a ByteStream body is loaded and repeats on a retry. A multipart upload streams (reading .content
        # raises RequestNotRead) and gets a new boundary on every send, so key those by URL alone. Two writes to one
        # URL are still told apart: the first one's retry clears its key, so the second is dropped as well.
        body = request.content if isinstance(request.stream, httpx.ByteStream) else b""
        key = (request.method, str(request.url), body)
        if request.method == "GET":
            return False
        if key in self.awaiting_retry:
            self.awaiting_retry.discard(key)
            return False
        self.awaiting_retry.add(key)
        self.dropped += 1
        return True

    def settle(self) -> None:
        """Fail if a dropped write was never retried, and forget it: the next send of it is a new write."""
        stale = sorted((method, url) for method, url, _ in self.awaiting_retry)
        self.awaiting_retry.clear()
        assert not stale, f"dropped and never retried: {stale}"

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


def test_every_write_loses_its_first_response_even_two_uploads_to_one_url() -> None:
    """The drop helper pairs a write with its retry, not with every later send of the same URL: a second upload to
    one URL (a new boundary each send, so only the URL keys it) is dropped like the first (pack be03111ad0)."""
    transport = _DropFirstResponse()

    def upload() -> httpx.Request:
        return httpx.Request("POST", "http://stack/storage/v1/object/b/k", files={"file": ("k", b"bytes")})

    assert [transport._drop(upload()) for _ in range(4)] == [True, False, True, False]  # write, retry, write, retry
    rpc = httpx.Request("POST", "http://stack/rest/v1/rpc/write_captions", json={"datasets": {}})
    assert [transport._drop(rpc), transport._drop(rpc), transport._drop(rpc)] == [True, False, True]
    assert transport._drop(httpx.Request("GET", "http://stack/rest/v1/caption")) is False
    assert transport.dropped == 4


def test_a_dropped_write_nobody_retried_is_reported_and_forgotten() -> None:
    """A write that is dropped and never retried must not make the next identical write look like its retry: that
    write would get through undropped, and the test using the helper would not see the loss it exists to cause.
    ``settle`` reports the stale write and clears it (audit pack-argus-lens-35c91c05fb)."""
    transport = _DropFirstResponse()

    def upload(data: bytes) -> httpx.Request:
        return httpx.Request("POST", "http://stack/storage/v1/object/b/k", files={"file": ("k", data)})

    assert transport._drop(upload(b"first")) is True  # dropped, and the caller gives up: no retry
    with pytest.raises(AssertionError, match="never retried.*storage/v1/object/b/k"):
        transport.settle()
    assert transport._drop(upload(b"second")) is True  # a new write, dropped: not the first one's retry
    assert transport._drop(upload(b"second")) is False
    transport.settle()  # every drop was retried
    assert transport.dropped == 2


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


def _require_local_stack(url: str | None) -> None:
    """Refuse a cleanup that is not aimed at a loopback Supabase. A hosted project is never this test's to empty."""
    from urllib.parse import urlparse

    host = urlparse(url or "").hostname
    if host not in {"localhost", "127.0.0.1", "::1"}:
        raise RuntimeError(
            f"refusing to delete lens.asset unless LENS_TEST_SUPABASE_URL is a local stack, not {host!r}"
        )


def _empty(exporter: _Exporter) -> None:
    """Delete the assets this file's dataset writes; captions, variants and fragments go with them.

    Only those hashes, and only on a local stack. A ``neq`` on every non-empty sha256 would wipe whatever else
    the target database held.
    """
    _require_local_stack(URL)
    client = exporter._exporter._client
    hashes = [asset.sha256 for asset, _ in _dataset()]
    exporter.run(client.schema("lens").table("asset").delete(returning="minimal").in_("sha256", hashes).execute())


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
    """Every write is delivered and its response lost, so each batch is sent twice: nothing is duplicated."""
    stack.write_many(_all_rows())
    counts, content = stack.counts(), {t: stack.read_rows(t) for t in TABLES}
    _empty(stack)

    transport = _DropFirstResponse()
    flaky = _make(stack.flavour, transport, batch=3)
    flaky.write_many(_all_rows())  # first sends: all applied, all "lost", all replayed
    assert transport.dropped == -(-len(CORPUS) // 3)
    transport.settle()  # every drop was replayed, so the second export's writes are dropped too
    assert stack.counts() == counts and {t: stack.read_rows(t) for t in TABLES} == content
    flaky.write_many(_all_rows())  # and a whole second export on top, each write dropped and replayed again
    assert transport.dropped == 2 * -(-len(CORPUS) // 3)
    transport.settle()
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
def test_stack_one_batch_can_carry_two_versions_and_a_relisted_caption(stack) -> None:
    """Rows that share a key inside one request are settled before the database sees them: the later one wins."""
    asset, result = _dataset()[0]
    smaller = CaptionResult(final_caption="a beach", caption_variants={"identity": "a beach"}, backend_name="wd14")
    batch = [result_to_rows(asset, result, version=v) for v in (1, 2)] + [result_to_rows(asset, smaller, version=1)]
    assert stack.write_many(batch) == 3
    assert {version: r for _, version, r in stack.read_results()} == {1: smaller, 2: result}
    assert stack.counts()["asset"] == 1


@needs_stack
def test_stack_refused_batch_writes_nothing_and_names_the_constraint(stack) -> None:
    """A row the database refuses fails the whole batch, as the client's APIError with the Postgres code."""
    from postgrest.exceptions import APIError

    batch = _all_rows()
    batch[-1].fragments[0]["source"] = "neither"
    with pytest.raises(APIError) as caught:
        stack.write_many(batch)
    assert caught.value.code == "23514"  # check_violation
    assert stack.counts() == dict.fromkeys(TABLES, 0)  # atomic: not even the good captions before it went in

    stack.write(_all_rows()[0])
    before = {t: stack.read_rows(t) for t in TABLES}
    changed = result_to_rows(*_dataset()[0])
    changed.caption["final_caption"] = "replaced"
    changed.fragments[0]["source"] = "neither"
    with pytest.raises(APIError):
        stack.write(changed)
    assert {t: stack.read_rows(t) for t in TABLES} == before  # a refused rewrite leaves the old caption whole


@needs_stack
def test_stack_a_rewrite_without_the_thumbnail_keeps_it(stack) -> None:
    """A caption written again by a caller that does not know the asset's thumbnail leaves ``thumbnail_key`` as it
    was; a new key replaces it (pack 86602a2199)."""
    import dataclasses

    asset, result = _dataset()[0]
    stack.write(result_to_rows(dataclasses.replace(asset, thumbnail_key="a" * 64), result))
    stack.write(result_to_rows(asset, result, version=2))  # thumbnail_key=None
    assert [row["thumbnail_key"] for row in stack.read_rows("asset")] == ["a" * 64]
    stack.write(result_to_rows(dataclasses.replace(asset, thumbnail_key="b" * 64), result))
    assert [row["thumbnail_key"] for row in stack.read_rows("asset")] == ["b" * 64]


@needs_stack
def test_stack_write_function_is_closed_to_the_publishable_key(stack) -> None:
    """Only the secret key may call the write function or read the tables."""
    from postgrest.exceptions import APIError

    import supabase

    anon = ANON_KEY
    if not anon:
        pytest.skip("set LENS_TEST_SUPABASE_ANON_KEY (the local stack's publishable key)")
    stack.write(_all_rows()[0])
    client = supabase.create_client(URL, anon)
    with pytest.raises(APIError) as caught:
        SupabaseDatasetExporter(client).write(_all_rows()[1])
    assert caught.value.code == "42501"  # insufficient_privilege
    with pytest.raises(APIError) as read_caught:
        SupabaseDatasetExporter(client).read_rows("caption")
    assert read_caught.value.code == "42501"  # insufficient_privilege
    assert stack.counts()["caption"] == 1


def _assert_publishable_roles_cannot_reach_lens(conn: Any) -> None:
    """anon and authenticated cannot enter lens or create in it, read or write a relation (a foreign table
    included), use a sequence, or call a function.

    ``has_table_privilege`` does not see ``GRANT SELECT (col)`` (or INSERT, UPDATE, REFERENCES on a column), so
    a role that can read or write one column would otherwise pass (pack 1bcb46e0f2).
    """
    for role in ("anon", "authenticated"):
        assert conn.execute("SELECT has_schema_privilege(%s, 'lens', 'USAGE')", (role,)).fetchone() == (False,)
        # CREATE is its own grant: a role without USAGE could still plant an object in lens (pack e99a7375c1).
        assert conn.execute("SELECT has_schema_privilege(%s, 'lens', 'CREATE')", (role,)).fetchone() == (False,)
        tables = conn.execute(
            "SELECT c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace"
            " WHERE n.nspname = 'lens' AND c.relkind IN ('r', 'v', 'm', 'p', 'f')"
            " AND has_table_privilege(%s, c.oid, 'SELECT, INSERT, UPDATE, DELETE, TRUNCATE')",
            (role,),
        ).fetchall()
        assert tables == [], (role, tables)
        # Column grants are not table privileges. False for every lens relation, not merely an empty table grant.
        columns = conn.execute(
            "SELECT c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace"
            " WHERE n.nspname = 'lens' AND c.relkind IN ('r', 'v', 'm', 'p', 'f')"
            " AND has_any_column_privilege(%s, c.oid, 'SELECT, INSERT, UPDATE, REFERENCES')",
            (role,),
        ).fetchall()
        assert columns == [], (role, columns)
        # A sequence has its own privileges (nextval, currval, setval), which the probes above skip (pack 6df999a643).
        # CASE, because has_sequence_privilege raises on a table and a WHERE clause's order is the planner's.
        sequences = conn.execute(
            "SELECT c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace"
            " WHERE n.nspname = 'lens' AND c.relkind = 'S'"
            " AND CASE WHEN c.relkind = 'S' THEN has_sequence_privilege(%s, c.oid, 'USAGE, SELECT, UPDATE') END",
            (role,),
        ).fetchall()
        assert sequences == [], (role, sequences)
        # A trigger function can't be called directly, whatever its grant, so only callable ones count.
        functions = conn.execute(
            "SELECT p.oid::regprocedure::text FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace"
            " WHERE n.nspname = 'lens' AND p.prorettype <> 'trigger'::regtype"
            " AND has_function_privilege(%s, p.oid, 'EXECUTE')",
            (role,),
        ).fetchall()
        assert functions == [], (role, functions)


class _ColumnGrantResult:
    """One scripted probe: nothing granted, except to one role on the probe whose SQL contains *probe*."""

    def __init__(self, sql: str, params: object, column_role: str | None, probe: str) -> None:
        self.sql, self.params, self.column_role, self.probe = sql, params, column_role, probe

    def _granted(self) -> bool:
        return (
            self.column_role is not None
            and self.probe in self.sql
            and isinstance(self.params, tuple)
            and self.params[:1] == (self.column_role,)
        )

    def fetchone(self) -> tuple[bool]:
        """A schema privilege: granted only when this is the scripted probe."""
        return (self._granted(),)

    def fetchall(self) -> list[tuple[str, ...]]:
        """Return the scripted grant (by default a column grant, which has_table_privilege would not report)."""
        return [("asset",)] if self._granted() else []


class _ColumnGrantConn:
    """Records privilege probes and answers them without a database."""

    def __init__(self, column_role: str | None = None, probe: str = "has_any_column_privilege") -> None:
        self.column_role, self.probe = column_role, probe
        self.queries: list[tuple[str, object]] = []

    def execute(self, sql: str, params: object = None) -> _ColumnGrantResult:
        """Record one statement."""
        self.queries.append((sql, params))
        return _ColumnGrantResult(sql, params, self.column_role, self.probe)


def test_reach_check_rejects_a_column_grant_has_table_privilege_misses() -> None:
    """GRANT SELECT (col) does not show up in has_table_privilege; the reach check must still fail."""
    quiet = _ColumnGrantConn()
    _assert_publishable_roles_cannot_reach_lens(quiet)
    column_probes = [(sql, params) for sql, params in quiet.queries if "has_any_column_privilege" in sql]
    assert [params for _, params in column_probes] == [("anon",), ("authenticated",)]
    assert column_probes and all(
        "SELECT, INSERT, UPDATE, REFERENCES" in sql and "n.nspname = 'lens'" in sql for sql, _ in column_probes
    )
    # The table probe is empty, so only the column probe can fail the check.
    with pytest.raises(AssertionError, match="anon"):
        _assert_publishable_roles_cannot_reach_lens(_ColumnGrantConn(column_role="anon"))


@pytest.mark.parametrize("role", ["anon", "authenticated"])
def test_reach_check_rejects_create_on_the_schema_without_usage(role: str) -> None:
    """GRANT CREATE ON SCHEMA is separate from USAGE: a role with only CREATE fails the check (pack e99a7375c1)."""
    with pytest.raises(AssertionError):
        _assert_publishable_roles_cannot_reach_lens(_ColumnGrantConn(column_role=role, probe="'lens', 'CREATE'"))


@pytest.mark.parametrize("role", ["anon", "authenticated"])
def test_reach_check_covers_sequences_and_foreign_tables(role: str) -> None:
    """A sequence grant fails the check, and the relation probes take in foreign tables (pack 6df999a643)."""
    quiet = _ColumnGrantConn()
    _assert_publishable_roles_cannot_reach_lens(quiet)
    relation_probes = [sql for sql, _ in quiet.queries if "has_table_privilege" in sql or "has_any_column" in sql]
    assert len(relation_probes) == 4 and all("'f'" in sql.split("relkind IN", 1)[1] for sql in relation_probes)
    sequence_probes = [(sql, params) for sql, params in quiet.queries if "has_sequence_privilege" in sql]
    assert [params for _, params in sequence_probes] == [("anon",), ("authenticated",)]
    assert all("c.relkind = 'S'" in sql and "USAGE, SELECT, UPDATE" in sql for sql, _ in sequence_probes)
    with pytest.raises(AssertionError, match=role):
        _assert_publishable_roles_cannot_reach_lens(_ColumnGrantConn(column_role=role, probe="has_sequence_privilege"))


@needs_pg
def test_stack_anon_and_authenticated_cannot_reach_the_dataset() -> None:
    """What the database grants, not what the migration text says: anon and authenticated (the publishable key
    and a signed-in user) can't enter the lens schema or create in it, read or write a table (including one column of it), use a
    sequence, or call a function. has_table_privilege does not see a column grant, so that is checked separately. Revoking
    from PUBLIC is only enough if no role was granted EXECUTE some other way, so this checks each role
    (packs 8cddfa47f6, ad710dce93, 1bcb46e0f2)."""
    import psycopg

    with psycopg.connect(PG_URL) as conn:
        _assert_publishable_roles_cannot_reach_lens(conn)


@needs_pg
def test_stack_read_only_role_can_run_the_search_function() -> None:
    """The MCP server's read-only role is granted EXECUTE on ``lens.match_captions``, and it can run it: it reaches
    the schema and the embeddings table through pg_read_all_data, and bypasses row level security (pack
    7ad5b606ba). Checked by privilege, because the postgres login may not SET ROLE to it."""
    import psycopg

    role = "supabase_read_only_user"
    with psycopg.connect(PG_URL) as conn:
        if not conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (role,)).fetchone():
            pytest.skip(f"no {role} in this database")
        assert conn.execute(
            "SELECT has_function_privilege(%(r)s, 'lens.match_captions(text, text, integer)', 'EXECUTE'),"
            " has_schema_privilege(%(r)s, 'lens', 'USAGE'),"
            " has_table_privilege(%(r)s, 'lens.caption_embedding', 'SELECT'),"
            " (SELECT rolbypassrls FROM pg_roles WHERE rolname = %(r)s)",
            {"r": role},
        ).fetchone() == (True, True, True, True)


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
