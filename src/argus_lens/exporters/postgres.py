"""Postgres exporter: writes the caption dataset of ``exporters.dataset`` with psycopg (#161).

Needs the ``postgres`` extra. Works on any PostgreSQL 14+ (the change feed's ``CREATE OR REPLACE TRIGGER`` needs
14); nothing here is specific to a hosting platform.

Each caption is written in one transaction and is idempotent per asset and caption version: writing the same
asset and version again replaces that caption's rows, so a retried or repeated export never duplicates a variant
or leaves a stale fragment behind.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any

from argus_lens.exporters.dataset import (
    CHANGE_TABLE,
    COLUMNS,
    COMMENT_STATEMENTS,
    EMBEDDING_TABLE,
    JSON_COLUMNS,
    MATCH_FUNCTION,
    PRIMARY_KEYS,
    SCHEMA,
    SCHEMA_STATEMENTS,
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
    import psycopg
    from psycopg import sql
    from psycopg.pq import TransactionStatus
    from psycopg.rows import dict_row
    from psycopg.types.json import Jsonb
except ImportError as exc:  # pragma: no cover - exercised only without the extra
    raise ImportError("The Postgres exporter requires: pip install argus-lens[postgres]") from exc


def _upsert_sql(table: str) -> str:
    """``INSERT ... ON CONFLICT (pk) DO UPDATE`` for *table*, a known table (``TABLES``).

    Table and column names come from this package's constants (``COLUMNS``, never a row's keys), and every value is
    a bound parameter. A row key outside ``COLUMNS`` is not written, as on the Supabase path.
    """
    key = PRIMARY_KEYS[table]
    columns = COLUMNS[table]
    updates = [upsert_assignment(table, c) for c in columns if c not in key]
    action = f"DO UPDATE SET {', '.join(updates)}" if updates else "DO NOTHING"
    placeholders = ", ".join(f"%({c})s" for c in columns)
    return (
        f"INSERT INTO {SCHEMA}.{table} ({', '.join(columns)}) VALUES ({placeholders}) "
        f"ON CONFLICT ({', '.join(key)}) {action}"
    )


# A JSON column left out of a row is the schema default, never JSON null. Each of these is ``jsonb NOT NULL``.
_JSON_WHEN_NONE: dict[tuple[str, str], Any] = {
    ("asset", "exif"): {},
    ("caption", "profile"): {},
    ("caption", "metadata"): {},
    ("caption", "removed_phrases"): [],
    ("caption", "compaction_notes"): [],
}


def _params(table: str, row: dict[str, Any]) -> dict[str, Any]:
    """*row* with its JSON columns wrapped for psycopg.

    ``None`` is the column's default object or array. These columns are ``jsonb NOT NULL``, so SQL NULL is
    rejected, and JSON null is not the default the schema names.
    """

    def _one(key: str, value: Any) -> Any:
        if key not in JSON_COLUMNS[table]:
            return value
        if value is None:
            value = _JSON_WHEN_NONE[table, key]
        return Jsonb(value)

    return {k: _one(k, v) for k, v in row.items()}


def _select_all(cur: psycopg.Cursor[dict[str, Any]], table: str) -> list[dict[str, Any]]:
    """Every row of *table* (one of ``TABLES``) read on *cur*, ordered by its primary key."""
    # *table* can be a caller's argument (checked against TABLES by read_rows), so it is quoted as an identifier.
    query = sql.SQL("SELECT * FROM {}.{} ORDER BY {}").format(
        sql.Identifier(SCHEMA),
        sql.Identifier(table),
        sql.SQL(", ").join(sql.Identifier(key) for key in PRIMARY_KEYS[table]),
    )
    cur.execute(query)
    return list(cur.fetchall())


class PostgresDatasetExporter:
    """Write and re-read caption dataset rows over one psycopg connection.

    Pass a connection string, or an open ``psycopg.Connection`` the caller keeps ownership of (``close()`` then
    leaves it open). The schema is created by :meth:`ensure_schema`, not on construction, so a read-only role
    can still read.
    """

    def __init__(self, conninfo_or_connection: str | psycopg.Connection[Any]) -> None:
        self._owned = isinstance(conninfo_or_connection, str)
        self._conn: psycopg.Connection[Any] = (
            psycopg.connect(conninfo_or_connection) if self._owned else conninfo_or_connection
        )

    def ensure_schema(self) -> None:
        """Create the ``lens`` schema, its tables and their comments if they are missing. Safe to call again."""
        with self._conn.transaction(), self._conn.cursor() as cur:
            for statement in (*SCHEMA_STATEMENTS, *COMMENT_STATEMENTS):
                cur.execute(statement)

    def write(self, rows: DatasetRows) -> None:
        """Write one caption's rows in a single transaction, replacing that asset and version if present.

        The variant and fragment rows of the caption are deleted and rewritten, so a caption that now has fewer
        of them leaves none of the old ones behind. Other versions of the same asset are untouched.
        """
        key = {"asset_sha256": rows.caption["asset_sha256"], "version": rows.caption["version"]}
        with self._conn.transaction(), self._conn.cursor() as cur:
            for table in ("caption_fragment", "caption_variant"):
                cur.execute(
                    f"DELETE FROM {SCHEMA}.{table} WHERE asset_sha256 = %(asset_sha256)s AND version = %(version)s",
                    key,
                )
            for table, table_rows in rows.as_dict().items():
                if table_rows:
                    sql = _upsert_sql(table)
                    cur.executemany(sql, [_params(table, row) for row in table_rows])

    def write_many(self, all_rows: Iterable[DatasetRows]) -> int:
        """Write each caption in its own transaction; return how many were written."""
        written = 0
        for rows in all_rows:
            self.write(rows)
            written += 1
        return written

    def ensure_vector_schema(self) -> None:
        """Create the embeddings table and its search function. Needs the pgvector extension to be installable.

        Separate from :meth:`ensure_schema` because a Postgres without pgvector can still hold the captions.
        """
        with self._conn.transaction(), self._conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            for statement in (*VECTOR_STATEMENTS, *VECTOR_COMMENT_STATEMENTS):
                cur.execute(statement)

    def write_embeddings(self, rows: Iterable[dict[str, Any]]) -> int:
        """Upsert embedding rows (from ``dataset.embedding_row``) in one transaction; return how many."""
        sql = (
            f"INSERT INTO {SCHEMA}.{EMBEDDING_TABLE} (asset_sha256, version, model, embedding) "
            "VALUES (%(asset_sha256)s, %(version)s, %(model)s, %(embedding)s::vector) "
            "ON CONFLICT (asset_sha256, version, model) DO UPDATE SET embedding = EXCLUDED.embedding"
        )
        written = 0
        with self._conn.transaction(), self._conn.cursor() as cur:
            for row in rows:
                cur.execute(sql, row)
                written += 1
        return written

    def read_embeddings(self) -> list[dict[str, Any]]:
        """Every embedding row, ordered by key, with ``embedding`` as a list of floats."""
        with self._conn.transaction(), self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                f"SELECT asset_sha256, version, model, embedding::text AS embedding FROM {SCHEMA}.{EMBEDDING_TABLE} "
                "ORDER BY asset_sha256, version, model"
            )
            return [{**row, "embedding": parse_vector(row["embedding"])} for row in cur.fetchall()]

    def nearest(self, query: Iterable[float], model: str, k: int = 10) -> list[dict[str, Any]]:
        """The *k* captions whose *model* embedding is closest to *query*, by cosine distance, closest first.

        Each result has ``asset_sha256``, ``version`` and ``distance``. *query* must have the length of that
        model's embeddings.
        """
        with self._conn.transaction(), self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(f"SELECT * FROM {SCHEMA}.{MATCH_FUNCTION}(%s, %s, %s)", (vector_literal(query), model, k))
            return cur.fetchall()

    def read_changes(self, after: int = 0) -> list[dict[str, Any]]:
        """Rows of the change feed with ``seq`` greater than *after*, in order.

        One row per caption write or delete (``seq``, ``asset_sha256``, ``version``, ``op``). ``seq`` follows
        commit order, so a reader that keeps the last ``seq`` it handled misses nothing by asking for what is
        after it.
        """
        with self._conn.transaction(), self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(f"SELECT * FROM {SCHEMA}.{CHANGE_TABLE} WHERE seq > %s ORDER BY seq", (after,))
            return cur.fetchall()

    def read_rows(self, table: str) -> list[dict[str, Any]]:
        """Every row of *table* as dicts, ordered by its primary key."""
        if table not in TABLES:
            raise ValueError(f"Unknown table: {table!r}. Choose from: {', '.join(TABLES)}")
        # In a transaction block of its own: a bare SELECT would leave psycopg's implicit transaction open, and
        # a later write() would then be a savepoint inside it, never committed.
        with self._conn.transaction(), self._conn.cursor(row_factory=dict_row) as cur:
            return _select_all(cur, table)

    def read_results(self) -> Iterator[tuple[str, int, CaptionResult]]:
        """Yield ``(asset_sha256, version, CaptionResult)`` for every caption, rebuilt from its rows.

        The captions and their variants are read in one REPEATABLE READ transaction, so both come from the same
        snapshot: a write() that commits between the two reads can't pair a caption with another revision's
        variants. On a connection whose caller already has a transaction open the isolation level can no longer
        be set, and the reads run at that transaction's level.
        """
        # SET TRANSACTION must be the transaction's first statement, which it is only when the block below is
        # what begins the transaction.
        begins = self._conn.info.transaction_status == TransactionStatus.IDLE
        with self._conn.transaction(), self._conn.cursor(row_factory=dict_row) as cur:
            if begins:
                cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            captions = _select_all(cur, "caption")
            variants = _select_all(cur, "caption_variant")
        yield from rows_to_results(captions, variants)

    def close(self) -> None:
        """Close the connection if this exporter opened it."""
        if self._owned:
            self._conn.close()

    def __enter__(self) -> PostgresDatasetExporter:
        """Use as a context manager: the connection is closed on exit when this exporter owns it."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Close on exit."""
        self.close()
