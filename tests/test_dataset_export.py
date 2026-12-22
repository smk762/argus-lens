"""The caption dataset rows and the Postgres exporter (#161).

The row layer is tested everywhere. The database tests need a PostgreSQL to write to: set ``LENS_TEST_PG_URL``
(e.g. ``postgresql://postgres:lens@127.0.0.1:55432/postgres``) or they skip. They create the ``lens`` schema in
that database if it is missing, and empty its tables.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import functools
import json
import os
from pathlib import Path

import pytest

from argus_lens.assembly.composer import compose_caption_result
from argus_lens.exporters.dataset import (
    JSON_COLUMNS,
    PRIMARY_KEYS,
    TABLES,
    DatasetRows,
    ExportAsset,
    drop_location,
    result_to_rows,
    rows_to_result,
)
from argus_lens.types import CaptionResult, CaptionTargetProfile

CORPUS = json.loads((Path(__file__).parent / "fixtures" / "caption_corpus.json").read_text())

EXIF = {
    "camera": "FUJIFILM X-T5",
    "iso": 400,
    "taken_at": "2025-06-14T19:42:10",
    "GPSInfo": {"GPSLatitude": [51, 30, 26.4], "GPSLongitude": [0, 7, 39.6]},
    "gps_latitude": 51.5074,
    "Longitude": -0.1278,
    "maker": {"lens": "XF 33mm", "GPSAltitude": 35, "LocationCreated": "London"},
}


# What a leak of EXIF's location would look like in stored text: its coordinates as numbers (decimal and the
# seconds of the DMS form) and the names of its location keys, lower-cased.
LOCATION_MARKERS = ("51.5074", "-0.1278", "26.4", "39.6", "gps", "latitude", "longitude", "location", "london")


def _location_leaks(text: str) -> list[str]:
    """The :data:`LOCATION_MARKERS` found in *text*, ignoring case."""
    text = text.lower()
    return [marker for marker in LOCATION_MARKERS if marker in text]


@functools.cache
def _composed() -> tuple[tuple[ExportAsset, CaptionResult], ...]:
    """The caption corpus run through the real assembly pipeline, each with a made-up asset.

    Composed once: the ``training`` variant drops tags at random, so a second compose is a different caption.
    """
    pairs = []
    for index, entry in enumerate(CORPUS):
        result = compose_caption_result(
            trigger_word="sks_person",
            tags=entry.get("tags", ""),
            prose=entry.get("prose", ""),
            target_profile=CaptionTargetProfile(),
            image_index=index,
            backend_name="hybrid",
        )
        if index == 0:  # one refined caption, so refine_model has a value to carry
            result.metadata["refine"] = {"rewriter": "ollama", "model": "qwen3:4b-instruct", "accepted": ["identity"]}
        asset = ExportAsset(
            sha256=f"{index:064x}", name=f"{entry['id']}.jpg", uri=f"file:///photos/{entry['id']}.jpg",
            width=1024, height=768, exif=EXIF if index % 2 == 0 else {},
        )  # fmt: skip
        pairs.append((asset, result))
    return tuple(pairs)


def _dataset() -> list[tuple[ExportAsset, CaptionResult]]:
    """A fresh copy of the composed dataset, so a test may modify what it gets."""
    return copy.deepcopy(list(_composed()))


def _all_rows() -> list[DatasetRows]:
    """The whole dataset as rows, at caption version 1."""
    return [result_to_rows(asset, result, lens_version="9.9.9") for asset, result in _dataset()]


# --- the row layer (no database) ---


def test_rows_rebuild_the_source_result_exactly() -> None:
    """Rows -> CaptionResult matches the source on every corpus entry, after a JSON round trip (what jsonb does)."""
    for asset, result in _dataset():
        rows = result_to_rows(asset, result)
        caption = json.loads(json.dumps(rows.caption))
        variants = json.loads(json.dumps(list(reversed(rows.variants))))  # row order must not matter
        rebuilt = rows_to_result(caption, variants)
        assert rebuilt == result
        assert list(rebuilt.caption_variants) == list(result.caption_variants)  # variant order survives


def test_every_caption_result_field_is_exported() -> None:
    """A field added to CaptionResult must be carried by the rows, or this fails (the round trip would lose it)."""
    values = {
        "final_caption": "a", "caption_variants": {"identity": "a", "training": "b"}, "selected_category": "setting",
        "removed_phrases": ["x"], "compaction_notes": ["y"], "raw_tags": "t", "raw_prose": "p", "backend_name": "wd14",
        "metadata": {"buckets": {"tags": {"setting": ["beach"]}, "prose": {}}, "subjects": {"count": 2}},
    }  # fmt: skip
    assert set(values) == {f.name for f in dataclasses.fields(CaptionResult)}
    result = CaptionResult(**values)
    rows = result_to_rows(ExportAsset(sha256="ab" * 32, name="a.jpg"), result)
    assert rows_to_result(rows.caption, rows.variants) == result


def test_rows_carry_provenance_and_queryable_columns() -> None:
    """Backend, lens version, refine model, headcount and the profile are columns, not buried in metadata."""
    asset, result = _dataset()[0]
    rows = result_to_rows(asset, result, version=3, lens_version="1.2.3", profile={"target_style": "photo"})
    assert rows.caption["backend"] == "hybrid"
    assert rows.caption["lens_version"] == "1.2.3"
    assert rows.caption["refine_model"] == "qwen3:4b-instruct"
    assert rows.caption["subject_count"] == result.metadata["subjects"]["count"]
    assert rows.caption["profile"] == {"target_style": "photo"}
    assert rows.asset["camera"] == "FUJIFILM X-T5" and rows.asset["taken_at"] == "2025-06-14T19:42:10"
    assert {row["version"] for row in rows.variants + rows.fragments} == {3}
    unrefined = result_to_rows(*_dataset()[1])
    assert unrefined.caption["refine_model"] is None and unrefined.asset["camera"] is None


def test_fragment_rows_are_the_buckets() -> None:
    """One fragment row per bucket entry, by source and category, in bucket order."""
    for asset, result in _dataset():
        rows = result_to_rows(asset, result)
        rebuilt: dict[str, dict[str, list[str]]] = {"tags": {}, "prose": {}}
        for row in sorted(rows.fragments, key=lambda r: r["position"]):
            rebuilt[row["source"]].setdefault(row["category"], []).append(row["fragment"])
        buckets = result.metadata["buckets"]
        assert rebuilt == {source: {c: f for c, f in buckets[source].items() if f} for source in ("tags", "prose")}
    assert any(result_to_rows(a, r).fragments for a, r in _dataset())


def test_malformed_buckets_neither_crash_nor_split_into_characters() -> None:
    """A source that is not a mapping is skipped; a category that is not a list yields no fragments."""
    buckets = {"tags": ["beach"], "prose": {"setting": "on a beach", "pose": {"k": "v"}, "action": ["walking", 3]}}
    result = CaptionResult(final_caption="a", metadata={"buckets": buckets})
    rows = result_to_rows(ExportAsset(sha256="ab" * 32, name="a.jpg"), result)
    assert [(r["source"], r["category"], r["position"], r["fragment"]) for r in rows.fragments] == [
        ("prose", "action", 0, "walking")
    ]


def test_location_is_dropped_from_exif_at_any_depth() -> None:
    """GPS and other location fields never reach a row; everything else does, and the input is not modified."""
    before = json.dumps(EXIF, sort_keys=True)
    kept = drop_location(EXIF)
    assert kept == {
        "camera": "FUJIFILM X-T5", "iso": 400, "taken_at": "2025-06-14T19:42:10", "maker": {"lens": "XF 33mm"}
    }  # fmt: skip
    assert json.dumps(EXIF, sort_keys=True) == before
    row = result_to_rows(ExportAsset(sha256="cd" * 32, name="a.jpg", exif=EXIF), CaptionResult(final_caption="a"))
    dumped = json.dumps(row.as_dict()).lower()
    assert "gps" not in dumped and "51.5" not in dumped and "london" not in dumped
    assert _location_leaks(dumped) == []


def test_location_is_dropped_from_mappings_inside_lists() -> None:
    """A GPS key in a list of regions is dropped too, and the list keeps its other fields and its type."""
    exif = {"regions": [{"GPSLatitude": 1.5, "name": "face"}], "pair": ({"City": "London"}, 3)}
    assert drop_location(exif) == {"regions": [{"name": "face"}], "pair": ({}, 3)}
    assert exif["regions"][0]["GPSLatitude"] == 1.5  # the input is not modified


@pytest.mark.parametrize(
    "key",
    ["IPTC:City", "XMP-photoshop:City", "XMP-photoshop:Country", "IPTC:Province-State", "Xmp.photoshop.City",
     "Iptc.Application2.CountryName", "XMP:CountryCode", "IPTC:Sub-location", "IPTC:PostalCode", "XMP:Address",
     "Exif:ContactAddress", "XMP:Coordinates", "IPTC:Zip", "XMP:Timezone"],
)  # fmt: skip
def test_a_namespaced_location_key_is_dropped(key: str) -> None:
    """exiftool's group prefix or Exiv2's dotted path does not hide a city, state or country."""
    assert drop_location({key: "London", "XMP-photoshop:Credit": "me"}) == {"XMP-photoshop:Credit": "me"}


def test_no_comment_promises_a_unique_name() -> None:
    """``asset.name`` has no UNIQUE constraint, so the comments an agent reads must not say it is unique."""
    from argus_lens.exporters.dataset import COMMENT_STATEMENTS, SCHEMA_STATEMENTS

    assert not any("UNIQUE" in statement and "name" in statement for statement in SCHEMA_STATEMENTS)
    comments = [s for s in COMMENT_STATEMENTS if "lens.asset IS" in s or "lens.asset.name IS" in s]
    assert len(comments) == 2
    assert all("(unique)" not in s and "Unique." not in s for s in comments)
    assert "sha256 is the identity" in comments[1]


def test_rows_do_not_alias_the_result() -> None:
    """Changing a row afterwards leaves the source result alone."""
    asset, result = _dataset()[0]
    rows = result_to_rows(asset, result)
    rows.caption["metadata"]["buckets"]["tags"].clear()
    rows.caption["removed_phrases"].append("extra")
    assert result.metadata["buckets"]["tags"] and "extra" not in result.removed_phrases


def test_every_row_has_its_tables_primary_key() -> None:
    """The schema constants and the rows agree: each row carries its key, and JSON columns are real columns."""
    for rows in _all_rows():
        for table, table_rows in rows.as_dict().items():
            assert table in TABLES
            for row in table_rows:
                assert set(PRIMARY_KEYS[table]) <= set(row) and set(JSON_COLUMNS[table]) <= set(row)
    assert list(_all_rows()[0].as_dict()) == list(TABLES)  # parents before children


# --- the Postgres exporter ---


def test_change_feed_trigger_announces_a_moved_key_as_a_delete() -> None:
    """The feed trigger writes a delete for OLD's key when an UPDATE changes the key, not only a write for NEW's."""
    from argus_lens.exporters.dataset import SCHEMA_STATEMENTS

    (trigger,) = [s for s in SCHEMA_STATEMENTS if "CREATE OR REPLACE FUNCTION lens.record_caption_change()" in s]
    body = " ".join(trigger.split())
    assert (
        "IF TG_OP = 'DELETE' OR (TG_OP = 'UPDATE' AND (OLD.asset_sha256, OLD.version) IS DISTINCT FROM "
        "(NEW.asset_sha256, NEW.version)) THEN INSERT INTO lens.caption_change (asset_sha256, version, op) "
        "VALUES (OLD.asset_sha256, OLD.version, 'delete');"
    ) in body
    assert "IF TG_OP <> 'DELETE' THEN INSERT INTO lens.caption_change" in body


def test_a_captions_children_follow_it_when_its_key_moves() -> None:
    """Every foreign key onto ``lens.caption`` cascades on update as well as delete, so the key move the change feed
    announces does not fail on a caption with variants, fragments or embeddings; ``ensure_schema`` upgrades a table
    made before (pack 47cb420c80)."""
    from argus_lens.exporters.dataset import SCHEMA_STATEMENTS, VECTOR_STATEMENTS

    statements = [" ".join(s.split()) for s in (*SCHEMA_STATEMENTS, *VECTOR_STATEMENTS)]
    references = [s for s in statements if "REFERENCES lens.caption(asset_sha256, version)" in s]
    children = {s.split()[5] for s in references if s.startswith("CREATE TABLE")}
    assert children == {"lens.caption_variant", "lens.caption_fragment", "lens.caption_embedding"}
    for statement in references:
        assert "REFERENCES lens.caption(asset_sha256, version) ON UPDATE CASCADE ON DELETE CASCADE" in statement
    (upgrade,) = [s for s in statements if s.startswith("DO $$") and "confupdtype <> 'c'" in s]
    assert "relname IN ('caption_variant', 'caption_fragment', 'caption_embedding')" in upgrade


class _RecordingConnection:
    """Stands in for a psycopg connection: records the SQL a write sends, and runs none of it."""

    def __init__(self) -> None:
        self.sql: list[str] = []

    def transaction(self) -> contextlib.AbstractContextManager[None]:
        """A transaction block that does nothing."""
        return contextlib.nullcontext()

    def cursor(self, **_kwargs: object) -> contextlib.AbstractContextManager[_RecordingConnection]:
        """This object, as its own cursor."""
        return contextlib.nullcontext(self)

    def execute(self, sql: object, _params: object = None) -> None:
        """Record *sql*."""
        self.sql.append(str(sql))

    def executemany(self, sql: object, _params: object) -> None:
        """Record *sql*."""
        self.sql.append(str(sql))


def test_a_write_keeps_a_stored_thumbnail_the_row_leaves_null() -> None:
    """Re-exporting a caption without its asset's thumbnail_key does not erase the stored key, on either write path;
    every other asset column takes the new value (pack 86602a2199)."""
    pytest.importorskip("psycopg")
    pytest.importorskip("httpx")
    from argus_lens.exporters.postgres import PostgresDatasetExporter
    from argus_lens.exporters.supabase import migration_sql

    kept = "thumbnail_key = COALESCE(EXCLUDED.thumbnail_key, lens.asset.thumbnail_key)"
    conn = _RecordingConnection()
    PostgresDatasetExporter(conn).write(_all_rows()[0])  # type: ignore[arg-type]
    (asset_upsert,) = [sql for sql in conn.sql if sql.startswith("INSERT INTO lens.asset ")]
    assert kept in asset_upsert and "exif = EXCLUDED.exif" in asset_upsert
    (function,) = [s for s in migration_sql().split(";\n\n") if "CREATE OR REPLACE FUNCTION lens.write_captions" in s]
    assert kept in function and "exif = EXCLUDED.exif" in function
    assert asset_upsert.count("COALESCE") == function.count("COALESCE") == 1


class _SnapshotConnection:
    """Stands in for an idle psycopg connection: records each transaction block and the SQL run inside it."""

    def __init__(self) -> None:
        from psycopg.pq import TransactionStatus

        self.events: list[str] = []
        self.info = self
        self.transaction_status = TransactionStatus.IDLE

    @contextlib.contextmanager
    def transaction(self):  # noqa: ANN201
        """A transaction block that records what psycopg sends for it.

        As in psycopg, a block entered on an idle connection is the transaction (BEGIN ... COMMIT), and one
        entered inside a caller's open transaction is a savepoint in it, which never commits the caller's work.
        """
        from psycopg.pq import TransactionStatus

        if self.transaction_status != TransactionStatus.IDLE:
            self.events.append("SAVEPOINT")
            yield
            self.events.append("RELEASE")
            return
        self.events.append("BEGIN")
        self.transaction_status = TransactionStatus.INTRANS
        yield
        self.transaction_status = TransactionStatus.IDLE
        self.events.append("COMMIT")

    def cursor(self, **_kwargs: object) -> contextlib.AbstractContextManager[_SnapshotConnection]:
        """This object, as its own cursor."""
        return contextlib.nullcontext(self)

    def execute(self, query: object, _params: object = None) -> None:
        """Record *query* as text."""
        self.events.append(query if isinstance(query, str) else query.as_string(None))  # type: ignore[attr-defined]

    def fetchall(self) -> list[dict]:
        """No rows."""
        return []


def test_read_results_reads_captions_and_variants_from_one_snapshot() -> None:
    """Both tables are read in a single REPEATABLE READ transaction, so a write that commits between the two
    reads can't pair a caption with another revision's variants (pack ecb0e47ff7)."""
    pytest.importorskip("psycopg")
    from argus_lens.exporters.postgres import PostgresDatasetExporter

    conn = _SnapshotConnection()
    assert list(PostgresDatasetExporter(conn).read_results()) == []  # type: ignore[arg-type]
    assert conn.events == [
        "BEGIN",
        "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY",
        'SELECT * FROM "lens"."caption" ORDER BY "asset_sha256", "version"',
        'SELECT * FROM "lens"."caption_variant" ORDER BY "asset_sha256", "version", "variant"',
        "COMMIT",
    ]

    # Inside a caller's open transaction the level can't be set any more: the reads still share that transaction,
    # as a savepoint in it, and the transaction is left open for the caller to end.
    from psycopg.pq import TransactionStatus

    conn = _SnapshotConnection()
    conn.transaction_status = TransactionStatus.INTRANS
    assert list(PostgresDatasetExporter(conn).read_results()) == []  # type: ignore[arg-type]
    assert [e.split()[0] for e in conn.events] == ["SAVEPOINT", "SELECT", "SELECT", "RELEASE"]
    assert conn.transaction_status == TransactionStatus.INTRANS


def test_the_postgres_upsert_names_only_the_schemas_columns() -> None:
    """The plain-Postgres upsert takes table and column names from the schema constants, not from a row's keys,
    and sends every value as a bound parameter (pack 79064aef32)."""
    pytest.importorskip("psycopg")
    from argus_lens.exporters.dataset import COLUMNS
    from argus_lens.exporters.postgres import _upsert_sql

    for table in TABLES:
        sql = _upsert_sql(table)
        columns = ", ".join(COLUMNS[table])
        values = ", ".join(f"%({c})s" for c in COLUMNS[table])
        assert sql.startswith(f"INSERT INTO lens.{table} ({columns}) VALUES ({values}) ON CONFLICT ("), sql
    assert "thumbnail_key = COALESCE(EXCLUDED.thumbnail_key, lens.asset.thumbnail_key)" in _upsert_sql("asset")


def test_a_changed_final_caption_drops_its_embeddings() -> None:
    """The embeddings schema carries a trigger that deletes a caption's embeddings when its text changes, and only
    then: an embedding describes the final_caption it was computed from (pack 600c90fa49)."""
    from argus_lens.exporters.dataset import VECTOR_STATEMENTS

    (trigger,) = [s for s in VECTOR_STATEMENTS if "CREATE OR REPLACE TRIGGER" in s]
    body = " ".join(trigger.split())
    assert "AFTER UPDATE OF final_caption ON lens.caption" in body
    assert "WHEN (OLD.final_caption IS DISTINCT FROM NEW.final_caption)" in body
    (function,) = [s for s in VECTOR_STATEMENTS if "CREATE OR REPLACE FUNCTION lens.drop_stale_embeddings()" in s]
    assert "DELETE FROM lens.caption_embedding WHERE asset_sha256 = NEW.asset_sha256 AND version = NEW.version" in (
        " ".join(function.split())
    )


PG_URL = os.environ.get("LENS_TEST_PG_URL")
needs_pg = pytest.mark.skipif(not PG_URL, reason="set LENS_TEST_PG_URL to run the Postgres exporter tests")


@pytest.fixture
def exporter():
    """An exporter on an empty ``lens`` schema, emptied again afterwards.

    The tables are emptied, not dropped: the database may be a Supabase stack whose API has grants on them.
    """
    psycopg = pytest.importorskip("psycopg")
    from argus_lens.exporters.postgres import PostgresDatasetExporter

    with psycopg.connect(PG_URL, autocommit=True) as admin, PostgresDatasetExporter(PG_URL) as exp:
        exp.ensure_schema()
        exp.ensure_schema()  # idempotent
        admin.execute("TRUNCATE lens.asset CASCADE")
        yield exp
        admin.execute("TRUNCATE lens.asset CASCADE")


def _counts(exp) -> dict[str, int]:
    """Row count per table."""
    return {table: len(exp.read_rows(table)) for table in TABLES}


@needs_pg
def test_postgres_round_trip_matches_the_source_results(exporter) -> None:
    """Export -> re-read gives back every source CaptionResult, and the rows read equal the rows written."""
    dataset = _dataset()
    assert exporter.write_many(_all_rows()) == len(dataset)
    read = {sha: result for sha, version, result in exporter.read_results() if version == 1}
    assert read == {asset.sha256: result for asset, result in dataset}
    for table in TABLES:
        written = [row for rows in _all_rows() for row in rows.as_dict()[table]]
        key = PRIMARY_KEYS[table]
        assert exporter.read_rows(table) == sorted(written, key=lambda row: tuple(row[k] for k in key))


@needs_pg
def test_postgres_rewrite_is_idempotent(exporter) -> None:
    """Writing everything twice leaves the row counts and the content unchanged."""
    exporter.write_many(_all_rows())
    counts, content = _counts(exporter), {t: exporter.read_rows(t) for t in TABLES}
    exporter.write_many(_all_rows())
    assert _counts(exporter) == counts and {t: exporter.read_rows(t) for t in TABLES} == content
    assert counts["asset"] == counts["caption"] == len(CORPUS) and counts["caption_variant"] == 9 * len(CORPUS)


@needs_pg
def test_postgres_rewrite_replaces_one_version_and_leaves_the_others(exporter) -> None:
    """A changed caption for the same asset and version replaces its rows (no stale variant or fragment); another
    version of that asset is a second caption and is untouched."""
    asset, result = _dataset()[0]
    exporter.write(result_to_rows(asset, result, version=1))
    exporter.write(result_to_rows(asset, result, version=2))
    smaller = CaptionResult(
        final_caption="a beach", caption_variants={"identity": "a beach"}, backend_name="wd14",
        metadata={"buckets": {"tags": {"setting": ["beach"]}, "prose": {}}},
    )  # fmt: skip
    exporter.write(result_to_rows(asset, smaller, version=1))
    read = {version: r for _, version, r in exporter.read_results()}
    assert read == {1: smaller, 2: result}
    assert _counts(exporter)["asset"] == 1
    assert [r["fragment"] for r in exporter.read_rows("caption_fragment") if r["version"] == 1] == ["beach"]


@needs_pg
def test_postgres_failed_write_leaves_nothing_behind(exporter) -> None:
    """One caption is one transaction: a row the database refuses rolls the whole caption back."""
    import psycopg

    asset, result = _dataset()[0]
    rows = result_to_rows(asset, result)
    rows.fragments[0]["source"] = "neither"  # violates the CHECK constraint, after asset/caption/variants went in
    with pytest.raises(psycopg.errors.CheckViolation):
        exporter.write(rows)
    assert _counts(exporter) == dict.fromkeys(TABLES, 0)
    exporter.write(result_to_rows(asset, result))  # the connection is still usable
    assert _counts(exporter)["caption"] == 1


@needs_pg
def test_postgres_write_after_a_read_is_committed(exporter) -> None:
    """A read must not leave a transaction open: a write that follows it is visible to another connection at once,
    not held in a savepoint that is lost when the exporter closes."""
    import psycopg

    first, second = _all_rows()[:2]
    exporter.write(first)
    assert len(exporter.read_rows("caption")) == 1
    assert len(list(exporter.read_results())) == 1
    exporter.write(second)
    with psycopg.connect(PG_URL, autocommit=True) as other:
        assert other.execute("SELECT count(*) FROM lens.caption").fetchone()[0] == 2


@needs_pg
def test_postgres_change_feed_records_each_write_and_delete_in_order(exporter) -> None:
    """Every caption write appends one feed row and a delete appends one more; a failed write appends none."""
    import psycopg

    start = max((row["seq"] for row in exporter.read_changes()), default=0)
    rows = _all_rows()[:3]
    exporter.write_many(rows)
    exporter.write(rows[0])  # a repeated write is a write: it is announced again
    bad = result_to_rows(*_dataset()[3])
    bad.fragments[0]["source"] = "neither"
    with pytest.raises(psycopg.errors.CheckViolation):
        exporter.write(bad)
    with psycopg.connect(PG_URL, autocommit=True) as other:
        other.execute("DELETE FROM lens.asset WHERE sha256 = %s", (rows[1].asset["sha256"],))
    feed = exporter.read_changes(after=start)
    shas = [row.asset["sha256"] for row in rows]
    assert [(r["asset_sha256"], r["version"], r["op"]) for r in feed] == [
        (shas[0], 1, "write"), (shas[1], 1, "write"), (shas[2], 1, "write"), (shas[0], 1, "write"),
        (shas[1], 1, "delete"),
    ]  # fmt: skip
    assert [r["seq"] for r in feed] == sorted(r["seq"] for r in feed)
    assert exporter.read_changes(after=feed[-1]["seq"]) == []


@needs_pg
def test_postgres_change_feed_announces_a_key_changing_update_as_delete_then_write(exporter) -> None:
    """An UPDATE that moves a caption to another version deletes the old key in the feed, then writes the new one."""
    import psycopg

    rows = _all_rows()[0]
    sha = rows.asset["sha256"]
    exporter.write(rows)
    start = max(row["seq"] for row in exporter.read_changes())
    with psycopg.connect(PG_URL, autocommit=True) as other:
        other.execute("UPDATE lens.caption SET version = 5 WHERE asset_sha256 = %s AND version = 1", (sha,))
        other.execute("UPDATE lens.caption SET final_caption = 'edited' WHERE asset_sha256 = %s", (sha,))
    feed = exporter.read_changes(after=start)
    assert [(r["asset_sha256"], r["version"], r["op"]) for r in feed] == [
        (sha, 1, "delete"), (sha, 5, "write"), (sha, 5, "write"),
    ]  # fmt: skip


@needs_pg
def test_postgres_a_moved_caption_takes_its_variants_fragments_and_embeddings(exporter) -> None:
    """Moving a caption to another key moves its children with it instead of failing on their foreign keys
    (pack 47cb420c80), and the read-back caption is the one that was written, under the new key."""
    import psycopg

    from argus_lens.exporters.dataset import embedding_row

    exporter.ensure_vector_schema()
    asset, result = _dataset()[0]
    rows = result_to_rows(asset, result)
    assert rows.variants and rows.fragments
    exporter.write(rows)
    exporter.write_embeddings([embedding_row(asset.sha256, 1, "m", [1.0, 0.0])])
    with psycopg.connect(PG_URL, autocommit=True) as other:
        other.execute("UPDATE lens.caption SET version = 5 WHERE asset_sha256 = %s AND version = 1", (asset.sha256,))
    assert {row["version"] for row in exporter.read_rows("caption_variant")} == {5}
    assert len(exporter.read_rows("caption_variant")) == len(rows.variants)
    assert {row["version"] for row in exporter.read_rows("caption_fragment")} == {5}
    assert len(exporter.read_rows("caption_fragment")) == len(rows.fragments)
    assert [row["version"] for row in exporter.read_embeddings()] == [5]
    assert list(exporter.read_results()) == [(asset.sha256, 5, result)]


@needs_pg
def test_postgres_ensure_schema_upgrades_child_keys_made_without_on_update_cascade(exporter) -> None:
    """A database made before the children cascaded on update gets the cascading foreign keys from
    ``ensure_schema()``, and a second call changes nothing."""
    import psycopg

    exporter.ensure_vector_schema()
    children = ("caption_variant", "caption_fragment", "caption_embedding")
    query = (
        "SELECT t.relname, c.conname, c.confupdtype, c.confdeltype FROM pg_constraint c"
        " JOIN pg_class t ON t.oid = c.conrelid WHERE c.contype = 'f' AND c.confrelid = 'lens.caption'::regclass"
        " ORDER BY t.relname"
    )
    with psycopg.connect(PG_URL, autocommit=True) as admin:
        for child, name, _, _ in admin.execute(query).fetchall():  # put back the old, non-cascading keys
            admin.execute(
                f"ALTER TABLE lens.{child} DROP CONSTRAINT {name}, ADD CONSTRAINT {name} FOREIGN KEY "
                "(asset_sha256, version) REFERENCES lens.caption(asset_sha256, version) ON DELETE CASCADE"
            )
        assert {(r[0], r[2]) for r in admin.execute(query).fetchall()} == {(c, "a") for c in children}
        exporter.ensure_schema()
        upgraded = admin.execute(query).fetchall()
        assert {(r[0], r[2], r[3]) for r in upgraded} == {(c, "c", "c") for c in children}
        exporter.ensure_schema()
        assert admin.execute(query).fetchall() == upgraded


@needs_pg
def test_postgres_a_rewrite_without_the_thumbnail_keeps_it(exporter) -> None:
    """A caption written again without the asset's thumbnail_key leaves the stored key; a new key replaces it
    (pack 86602a2199)."""
    asset, result = _dataset()[0]
    exporter.write(result_to_rows(dataclasses.replace(asset, thumbnail_key="a" * 64), result))
    exporter.write(result_to_rows(asset, result, version=2))  # thumbnail_key=None
    assert [row["thumbnail_key"] for row in exporter.read_rows("asset")] == ["a" * 64]
    exporter.write(result_to_rows(dataclasses.replace(asset, thumbnail_key="b" * 64), result))
    assert [row["thumbnail_key"] for row in exporter.read_rows("asset")] == ["b" * 64]


@needs_pg
def test_postgres_stores_no_location(exporter) -> None:
    """What is in the database has no GPS: checked on the stored text, not on the rows we built."""
    # The search must be able to see a leak: every marker is in the EXIF the fixture rows were built from.
    assert _location_leaks(json.dumps(EXIF)) == list(LOCATION_MARKERS)
    assert any(asset.exif == EXIF for asset, _ in _dataset())
    exporter.write_many(_all_rows())
    tables = {t: exporter.read_rows(t) for t in TABLES}
    # And it must search real stored rows: every table holds what was written, so none passes by being empty
    # (pack 2abbd865b8). write_payload gives the rows per table, one per key, as the upserts leave them.
    from argus_lens.exporters.supabase import write_payload

    written = write_payload(_all_rows())
    assert {t: len(rows) for t, rows in tables.items()} == {t: len(written[t]) for t in TABLES}
    assert all(tables.values())
    assert _location_leaks(json.dumps(list(tables.values()), default=str)) == []
    assert any(row["camera"] == "FUJIFILM X-T5" for row in exporter.read_rows("asset"))


@needs_pg
def test_postgres_rewritten_caption_text_drops_its_embeddings(exporter) -> None:
    """Rewriting a caption with the same text keeps its embeddings; new text drops them, for that version only."""
    from argus_lens.exporters.dataset import embedding_row

    exporter.ensure_vector_schema()
    asset, result = _dataset()[0]
    for version in (1, 2):
        exporter.write(result_to_rows(asset, result, version=version))
    exporter.write_embeddings([embedding_row(asset.sha256, version, "m", [1.0, 0.0]) for version in (1, 2)])
    exporter.write(result_to_rows(asset, result, version=1))  # the same text again
    assert [row["version"] for row in exporter.read_embeddings()] == [1, 2]
    changed = dataclasses.replace(result, final_caption=result.final_caption + " at dusk")
    exporter.write(result_to_rows(asset, changed, version=1))
    assert [row["version"] for row in exporter.read_embeddings()] == [2]


def test_a_null_json_column_is_the_schema_default_not_json_null() -> None:
    """``None`` for a jsonb column is that column's default, not JSON null and not SQL NULL."""
    pytest.importorskip("psycopg")
    from argus_lens.exporters.postgres import _params

    exif = _params("asset", {"exif": None})["exif"]
    phrases = _params("caption", {"removed_phrases": None})["removed_phrases"]
    assert exif.obj == {}
    assert phrases.obj == []
