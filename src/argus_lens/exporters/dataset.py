"""The caption dataset as table rows: the one schema every database exporter writes (#161).

This module has no database dependency. It turns ``CaptionResult``s into plain row dicts and back, and holds the
DDL. A writer (``exporters.postgres`` today) only moves rows, so two write paths cannot disagree about the schema.

Tables, all in the ``lens`` schema (cortex's lineage store owns ``caption`` and ``source_asset`` in ``public``):

- ``asset``: one row per image, keyed by the sha256 of its bytes. EXIF is stored with location fields dropped.
- ``caption``: one row per asset and caption version: the final caption, the selected category, the raw model
  output, and where it came from (backend, lens version, refine model).
- ``caption_variant``: one row per variant (the six categories, ``training``, ``training_prose``, ``zeroshot``).
- ``caption_fragment``: one row per fragment of ``metadata.buckets``, by source (``tags``/``prose``) and category.

``caption.metadata`` keeps the result's whole metadata, so a re-read rebuilds the ``CaptionResult`` exactly. The
fragment rows repeat ``metadata.buckets`` in a form SQL can filter on; they are derived, never read back.
"""

from __future__ import annotations

import copy
import json
import math
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

from argus_lens.types import CaptionResult

SCHEMA = "lens"

#: Row dicts per table, in the order a writer must insert them (parents first).
TABLES: tuple[str, ...] = ("asset", "caption", "caption_variant", "caption_fragment")

#: The change feed table. Rows are appended by a trigger, never written by an exporter, so it is not in TABLES.
CHANGE_TABLE = "caption_change"

#: The embeddings table. Optional (it needs pgvector), so it is created by VECTOR_STATEMENTS and is not in TABLES.
EMBEDDING_TABLE = "caption_embedding"

#: The nearest-neighbour function both write paths query.
MATCH_FUNCTION = "match_captions"

#: The trigger function that drops a caption's embeddings when its final_caption changes.
STALE_EMBEDDINGS_FUNCTION = "drop_stale_embeddings"

#: Each table's primary key: what an upsert conflicts on.
PRIMARY_KEYS: dict[str, tuple[str, ...]] = {
    EMBEDDING_TABLE: ("asset_sha256", "version", "model"),
    "asset": ("sha256",),
    "caption": ("asset_sha256", "version"),
    "caption_variant": ("asset_sha256", "version", "variant"),
    "caption_fragment": ("asset_sha256", "version", "source", "category", "position"),
}

#: Every column of each table, in table order. A writer that names columns in SQL takes them from here.
COLUMNS: dict[str, tuple[str, ...]] = {
    "asset": ("sha256", "name", "uri", "width", "height", "camera", "taken_at", "exif", "thumbnail_key"),
    "caption": (
        "asset_sha256",
        "version",
        "final_caption",
        "selected_category",
        "raw_tags",
        "raw_prose",
        "backend",
        "lens_version",
        "refine_model",
        "subject_count",
        "profile",
        "removed_phrases",
        "compaction_notes",
        "metadata",
    ),  # fmt: skip
    "caption_variant": ("asset_sha256", "version", "variant", "position", "caption"),
    "caption_fragment": ("asset_sha256", "version", "source", "category", "position", "fragment"),
}

#: Columns an upsert keeps when the row written leaves them NULL. A caption write carries its asset row, and a caller
#: that does not know the asset's thumbnail must not erase the one already recorded.
KEPT_WHEN_NULL: dict[str, tuple[str, ...]] = {"asset": ("thumbnail_key",)}


def upsert_assignment(table: str, column: str) -> str:
    """The ``ON CONFLICT DO UPDATE SET`` item for *column* of *table*: the new value, or the stored one if it is NULL."""
    if column in KEPT_WHEN_NULL.get(table, ()):
        return f"{column} = COALESCE(EXCLUDED.{column}, {SCHEMA}.{table}.{column})"
    return f"{column} = EXCLUDED.{column}"


#: Columns holding JSON (``jsonb``): a writer wraps these for its driver.
JSON_COLUMNS: dict[str, tuple[str, ...]] = {
    "asset": ("exif",),
    "caption": ("profile", "removed_phrases", "compaction_notes", "metadata"),
    "caption_variant": (),
    "caption_fragment": (),
}

# One statement per entry: psycopg's extended protocol runs one command per execute().
SCHEMA_STATEMENTS: tuple[str, ...] = (
    f"CREATE SCHEMA IF NOT EXISTS {SCHEMA}",
    f"""
    CREATE TABLE IF NOT EXISTS {SCHEMA}.asset (
        sha256        text PRIMARY KEY,
        name          text NOT NULL,
        uri           text,
        width         integer,
        height        integer,
        camera        text,
        taken_at      text,
        exif          jsonb NOT NULL DEFAULT '{{}}'::jsonb,
        thumbnail_key text
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS {SCHEMA}.caption (
        asset_sha256      text NOT NULL REFERENCES {SCHEMA}.asset(sha256) ON DELETE CASCADE,
        version           integer NOT NULL,
        final_caption     text NOT NULL,
        selected_category text NOT NULL,
        raw_tags          text NOT NULL,
        raw_prose         text NOT NULL,
        backend           text NOT NULL,
        lens_version      text,
        refine_model      text,
        subject_count     integer,
        profile           jsonb NOT NULL DEFAULT '{{}}'::jsonb,
        removed_phrases   jsonb NOT NULL DEFAULT '[]'::jsonb,
        compaction_notes  jsonb NOT NULL DEFAULT '[]'::jsonb,
        metadata          jsonb NOT NULL DEFAULT '{{}}'::jsonb,
        PRIMARY KEY (asset_sha256, version)
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS {SCHEMA}.caption_variant (
        asset_sha256 text NOT NULL,
        version      integer NOT NULL,
        variant      text NOT NULL,
        position     integer NOT NULL,
        caption      text NOT NULL,
        PRIMARY KEY (asset_sha256, version, variant),
        FOREIGN KEY (asset_sha256, version) REFERENCES {SCHEMA}.caption(asset_sha256, version)
            ON UPDATE CASCADE ON DELETE CASCADE
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS {SCHEMA}.caption_fragment (
        asset_sha256 text NOT NULL,
        version      integer NOT NULL,
        source       text NOT NULL CHECK (source IN ('tags', 'prose')),
        category     text NOT NULL,
        position     integer NOT NULL,
        fragment     text NOT NULL,
        PRIMARY KEY (asset_sha256, version, source, category, position),
        FOREIGN KEY (asset_sha256, version) REFERENCES {SCHEMA}.caption(asset_sha256, version)
            ON UPDATE CASCADE ON DELETE CASCADE
    )
    """,
    f"CREATE INDEX IF NOT EXISTS caption_fragment_lookup_idx ON {SCHEMA}.caption_fragment (category, fragment)",
    # A caption's children follow it when an UPDATE moves it to a new key (the change feed below announces such a
    # move), so their foreign keys cascade on update as well as on delete. CREATE TABLE IF NOT EXISTS leaves a table
    # made before that alone: this re-declares any child foreign key that does not cascade on update yet, once.
    f"""
    DO $$
    DECLARE fk record;
    BEGIN
        FOR fk IN SELECT c.conrelid::regclass AS child, c.conname FROM pg_constraint c
                  JOIN pg_class t ON t.oid = c.conrelid
                  WHERE c.contype = 'f' AND c.confrelid = '{SCHEMA}.caption'::regclass AND c.confupdtype <> 'c'
                    AND t.relnamespace = '{SCHEMA}'::regnamespace
                    AND t.relname IN ('caption_variant', 'caption_fragment', '{EMBEDDING_TABLE}')
        LOOP
            EXECUTE format('ALTER TABLE %s DROP CONSTRAINT %I, ADD CONSTRAINT %I FOREIGN KEY (asset_sha256, version) '
                           'REFERENCES {SCHEMA}.caption(asset_sha256, version) ON UPDATE CASCADE ON DELETE CASCADE',
                           fk.child, fk.conname, fk.conname);
        END LOOP;
    END
    $$
    """,
    # The change feed: one row per caption write or delete, appended by the trigger below. A reader that keeps
    # the last ``seq`` it handled can ask for everything after it, which is how a subscriber fills the gap left
    # by a dropped connection. It has no foreign key on purpose: a delete is recorded after its caption is gone.
    f"""
    CREATE TABLE IF NOT EXISTS {SCHEMA}.{CHANGE_TABLE} (
        seq          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        asset_sha256 text NOT NULL,
        version      integer NOT NULL,
        op           text NOT NULL CHECK (op IN ('write', 'delete'))
    )
    """,
    # The advisory lock makes ``seq`` follow commit order: it is taken before the identity value and held to
    # the end of the transaction, so a lower seq is always committed before a higher one is handed out. Without
    # it a reader at seq 6 could miss a seq 5 that commits later. Caption writes are serialised as a result.
    f"""
    CREATE OR REPLACE FUNCTION {SCHEMA}.record_caption_change() RETURNS trigger
    LANGUAGE plpgsql SET search_path = '' AS $$
    BEGIN
        PERFORM pg_advisory_xact_lock(hashtext('{SCHEMA}.{CHANGE_TABLE}'));
        -- An UPDATE that moves a caption to a new key removes the old one: announce that as a delete, or a
        -- subscriber replaying the feed keeps a stale caption under the old key.
        IF TG_OP = 'DELETE' OR (TG_OP = 'UPDATE'
                AND (OLD.asset_sha256, OLD.version) IS DISTINCT FROM (NEW.asset_sha256, NEW.version)) THEN
            INSERT INTO {SCHEMA}.{CHANGE_TABLE} (asset_sha256, version, op)
                VALUES (OLD.asset_sha256, OLD.version, 'delete');
        END IF;
        IF TG_OP <> 'DELETE' THEN
            INSERT INTO {SCHEMA}.{CHANGE_TABLE} (asset_sha256, version, op)
                VALUES (NEW.asset_sha256, NEW.version, 'write');
        END IF;
        RETURN NULL;
    END
    $$
    """,
    f"""
    CREATE OR REPLACE TRIGGER caption_change AFTER INSERT OR UPDATE OR DELETE ON {SCHEMA}.caption
        FOR EACH ROW EXECUTE FUNCTION {SCHEMA}.record_caption_change()
    """,
)

# EXIF keys that say where a photo was taken. Matched on the lowercased key with separators removed.
# Embeddings, for a database with the pgvector extension already created (the caller creates it: where it lives
# differs between plain Postgres and Supabase). lens does not compute embeddings; it stores the vectors it is
# handed, as cortex's vector store does. The column has no fixed dimension so that models of different sizes can
# share the table; every vector of one model must have the same length, or a search over that model fails.
# ``vector`` and ``<=>`` are resolved through ``extensions`` (Supabase) or ``public`` (plain Postgres).
VECTOR_STATEMENTS: tuple[str, ...] = (
    f"""
    CREATE TABLE IF NOT EXISTS {SCHEMA}.{EMBEDDING_TABLE} (
        asset_sha256 text NOT NULL,
        version      integer NOT NULL,
        model        text NOT NULL,
        embedding    vector NOT NULL,
        PRIMARY KEY (asset_sha256, version, model),
        FOREIGN KEY (asset_sha256, version) REFERENCES {SCHEMA}.caption(asset_sha256, version)
            ON UPDATE CASCADE ON DELETE CASCADE
    )
    """,
    # Exact search by cosine distance (0 = same direction). The query is text in pgvector's form, "[1,2,3]", so
    # that it passes through an HTTP API unchanged. Ties are broken by key, so the order is the same everywhere.
    f"""
    CREATE OR REPLACE FUNCTION {SCHEMA}.{MATCH_FUNCTION}(query_embedding text, match_model text, match_count integer)
    RETURNS TABLE (asset_sha256 text, version integer, distance double precision)
    LANGUAGE sql STABLE SET search_path = extensions, public AS $$
        SELECT e.asset_sha256, e.version, (e.embedding <=> query_embedding::vector)::double precision AS distance
        FROM {SCHEMA}.{EMBEDDING_TABLE} e
        WHERE e.model = match_model
        ORDER BY distance, e.asset_sha256, e.version
        LIMIT match_count
    $$
    """,
    # An embedding describes the final_caption it was computed from. Rewriting a caption under the same key with
    # other text drops its embeddings, so a search never ranks it by the old text; the caption_change feed's 'write'
    # row for that rewrite is the cue to embed it again. A rewrite with the same text keeps them. A trigger, not a
    # line in write_captions: it covers both write paths, and it exists only where the embeddings table does.
    f"""
    CREATE OR REPLACE FUNCTION {SCHEMA}.{STALE_EMBEDDINGS_FUNCTION}() RETURNS trigger
    LANGUAGE plpgsql SET search_path = '' AS $$
    BEGIN
        DELETE FROM {SCHEMA}.{EMBEDDING_TABLE} WHERE asset_sha256 = NEW.asset_sha256 AND version = NEW.version;
        RETURN NULL;
    END
    $$
    """,
    f"""
    CREATE OR REPLACE TRIGGER {STALE_EMBEDDINGS_FUNCTION} AFTER UPDATE OF final_caption ON {SCHEMA}.caption
        FOR EACH ROW WHEN (OLD.final_caption IS DISTINCT FROM NEW.final_caption)
        EXECUTE FUNCTION {SCHEMA}.{STALE_EMBEDDINGS_FUNCTION}()
    """,
)


# Documentation for whoever queries the dataset, a person or an agent, kept in the database as COMMENT ON so
# that it travels with the schema: Supabase's MCP server returns it from ``list_tables``. One statement per
# table and column (tests/test_agent_query_eval.py checks none is missing). The agent-query eval (#161)
# measured what these are worth: see docs/supabase-writeup.md.
COMMENT_STATEMENTS: tuple[str, ...] = (
    f"""COMMENT ON SCHEMA {SCHEMA} IS 'Photos and the captions argus-lens wrote for them. A photo (asset) has one or more captions, numbered by version; variants, fragments and embeddings hang off a caption.'""",
    f"""COMMENT ON TABLE {SCHEMA}.asset IS 'One row per photo, keyed by sha256. People refer to a photo by name, but two photos can share one.'""",
    f"""COMMENT ON COLUMN {SCHEMA}.asset.sha256 IS 'sha256 of the image bytes; the photo''s identity and the join key (caption.asset_sha256).'""",
    f"""COMMENT ON COLUMN {SCHEMA}.asset.name IS 'File name people use for the photo. Not unique: two different images can have the same name; sha256 is the identity.'""",
    f"""COMMENT ON COLUMN {SCHEMA}.asset.uri IS 'Where the original image came from.'""",
    f"""COMMENT ON COLUMN {SCHEMA}.asset.width IS 'Pixels.'""",
    f"""COMMENT ON COLUMN {SCHEMA}.asset.height IS 'Pixels.'""",
    f"""COMMENT ON COLUMN {SCHEMA}.asset.camera IS 'Camera model from EXIF; NULL when not recorded.'""",
    f"""COMMENT ON COLUMN {SCHEMA}.asset.taken_at IS 'Capture time from EXIF as ISO 8601 text (2016-05-01T10:20:30); NULL when not recorded.'""",
    f"""COMMENT ON COLUMN {SCHEMA}.asset.exif IS 'EXIF facts as jsonb, each key present only when recorded: camera, make, lens, taken_at, iso, f_number, exposure_time, focal_length, software. Never location.'""",
    f"""COMMENT ON COLUMN {SCHEMA}.asset.thumbnail_key IS 'Key of the thumbnail in the lens-thumbnails storage bucket (sha256 of the thumbnail bytes).'""",
    f"""COMMENT ON TABLE {SCHEMA}.caption IS 'One row per caption of a photo. A photo can have several: filter on version (1 = first, highest = latest) or re-captioned photos are counted more than once.'""",
    f"""COMMENT ON COLUMN {SCHEMA}.caption.asset_sha256 IS 'The photo: asset.sha256.'""",
    f"""COMMENT ON COLUMN {SCHEMA}.caption.version IS 'Numbers the captions of one photo from 1. First caption = 1; latest = the highest version for that photo.'""",
    f"""COMMENT ON COLUMN {SCHEMA}.caption.final_caption IS 'The assembled caption, trimmed to a token budget. Drops many tags: to ask what a photo is tagged, use caption_fragment.'""",
    f"""COMMENT ON COLUMN {SCHEMA}.caption.selected_category IS 'Which category variant became final_caption: identity, wardrobe, pose_composition, setting, lighting or action.'""",
    f"""COMMENT ON COLUMN {SCHEMA}.caption.raw_tags IS 'The tagger''s unprocessed output, comma separated.'""",
    f"""COMMENT ON COLUMN {SCHEMA}.caption.raw_prose IS 'The prose model''s unprocessed description.'""",
    f"""COMMENT ON COLUMN {SCHEMA}.caption.backend IS 'The lens backend that produced the caption.'""",
    f"""COMMENT ON COLUMN {SCHEMA}.caption.lens_version IS 'The argus-lens version that produced the caption.'""",
    f"""COMMENT ON COLUMN {SCHEMA}.caption.refine_model IS 'The LLM that rewrote the caption, when refinement ran; else NULL.'""",
    f"""COMMENT ON COLUMN {SCHEMA}.caption.subject_count IS 'Headcount: how many people the caption found. NULL when none was reported.'""",
    f"""COMMENT ON COLUMN {SCHEMA}.caption.profile IS 'What the caption was made for, as jsonb: target_backend (sdxl, flux), target_category, target_style.'""",
    f"""COMMENT ON COLUMN {SCHEMA}.caption.removed_phrases IS 'jsonb array of strings: phrases assembly removed from the prose.'""",
    f"""COMMENT ON COLUMN {SCHEMA}.caption.compaction_notes IS 'jsonb array of strings: what assembly did to shorten or repair the caption.'""",
    f"""COMMENT ON COLUMN {SCHEMA}.caption.metadata IS 'jsonb: monochrome (boolean), subjects (how the headcount was reached), tag_reconcile (added, dropped, notes), empty_categories, buckets (a copy of the fragments).'""",
    f"""COMMENT ON TABLE {SCHEMA}.caption_variant IS 'Nine named rewrites per caption: one per category (identity, wardrobe, pose_composition, setting, lighting, action) plus training, training_prose and zeroshot.'""",
    f"""COMMENT ON COLUMN {SCHEMA}.caption_variant.asset_sha256 IS 'With version: the caption this variant belongs to.'""",
    f"""COMMENT ON COLUMN {SCHEMA}.caption_variant.version IS 'The caption''s version (see caption.version).'""",
    f"""COMMENT ON COLUMN {SCHEMA}.caption_variant.variant IS 'identity, wardrobe, pose_composition, setting, lighting, action, training, training_prose or zeroshot.'""",
    f"""COMMENT ON COLUMN {SCHEMA}.caption_variant.position IS 'Order of the variants within one caption.'""",
    f"""COMMENT ON COLUMN {SCHEMA}.caption_variant.caption IS 'The variant''s text.'""",
    f"""COMMENT ON TABLE {SCHEMA}.caption_fragment IS 'The pieces of a caption, sorted into category buckets. One tag or one prose clause per row, so count photos with count(DISTINCT asset_sha256).'""",
    f"""COMMENT ON COLUMN {SCHEMA}.caption_fragment.asset_sha256 IS 'With version: the caption this fragment belongs to.'""",
    f"""COMMENT ON COLUMN {SCHEMA}.caption_fragment.version IS 'The caption''s version (see caption.version).'""",
    f"""COMMENT ON COLUMN {SCHEMA}.caption_fragment.source IS 'tags (from the tagger: one lowercase tag per row) or prose (from the prose model: one clause per row).'""",
    f"""COMMENT ON COLUMN {SCHEMA}.caption_fragment.category IS 'The bucket: identity, wardrobe, pose_composition, setting, lighting, action, or unclassified. Most tags are unclassified.'""",
    f"""COMMENT ON COLUMN {SCHEMA}.caption_fragment.position IS 'Order within one caption, source and category.'""",
    f"""COMMENT ON COLUMN {SCHEMA}.caption_fragment.fragment IS 'The tag or clause. "Tagged X" means source = ''tags'' AND fragment = ''X''.'""",
    f"""COMMENT ON TABLE {SCHEMA}.caption_change IS 'Change feed: one row per caption write or delete, in commit order.'""",
    f"""COMMENT ON COLUMN {SCHEMA}.caption_change.seq IS 'Position in the feed; follows commit order.'""",
    f"""COMMENT ON COLUMN {SCHEMA}.caption_change.asset_sha256 IS 'With version: the caption that changed.'""",
    f"""COMMENT ON COLUMN {SCHEMA}.caption_change.version IS 'The caption''s version.'""",
    f"""COMMENT ON COLUMN {SCHEMA}.caption_change.op IS 'write or delete.'""",
)

# The same for the embeddings table and its search function, applied with VECTOR_STATEMENTS.
VECTOR_COMMENT_STATEMENTS: tuple[str, ...] = (
    f"""COMMENT ON TABLE {SCHEMA}.caption_embedding IS 'A pgvector embedding of each caption''s final text. Compare with cosine distance, written OPERATOR(extensions.<=>) because the extensions schema is not on a read-only search path.'""",
    f"""COMMENT ON COLUMN {SCHEMA}.caption_embedding.asset_sha256 IS 'With version: the caption that was embedded.'""",
    f"""COMMENT ON COLUMN {SCHEMA}.caption_embedding.version IS 'The caption''s version (see caption.version).'""",
    f"""COMMENT ON COLUMN {SCHEMA}.caption_embedding.model IS 'The embedding model. Only compare vectors of the same model.'""",
    f"""COMMENT ON COLUMN {SCHEMA}.caption_embedding.embedding IS 'pgvector vector (type extensions.vector).'""",
    f"""COMMENT ON FUNCTION {SCHEMA}.{MATCH_FUNCTION}(text, text, integer) IS 'Nearest captions to a query embedding by cosine distance (0 = same direction), for one model. Pass the query as pgvector text, e.g. (SELECT embedding::text FROM {SCHEMA}.{EMBEDDING_TABLE} WHERE ...). Returns asset_sha256, version, distance, nearest first.'""",
    f"""COMMENT ON FUNCTION {SCHEMA}.{STALE_EMBEDDINGS_FUNCTION}() IS 'Trigger: when a caption''s final_caption changes, its embeddings are deleted, because an embedding is valid only for the text it was computed from. The caption_change write row for that caption is the cue to embed it again.'""",
)


def vector_literal(vector: Iterable[float]) -> str:
    """*vector* in pgvector's text form, ``[1.0,2.5]``. Empty, or holding a NaN or an infinity, is refused."""
    values = [float(value) for value in vector]
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError("An embedding needs at least one value, all of them finite")
    return "[" + ",".join(repr(value) for value in values) + "]"


def parse_vector(text: str | list[float]) -> list[float]:
    """A stored embedding as floats. pgvector keeps single precision, so values come back rounded to float32."""
    return [float(value) for value in (json.loads(text) if isinstance(text, str) else text)]


def embedding_row(asset_sha256: str, version: int, model: str, vector: Iterable[float]) -> dict[str, Any]:
    """One row of the embeddings table: *vector* is *model*'s embedding of caption ``(asset_sha256, version)``."""
    if not model:
        raise ValueError("An embedding needs the name of the model that produced it")
    return {"asset_sha256": asset_sha256, "version": version, "model": model, "embedding": vector_literal(vector)}


_LOCATION_KEY_PARTS = (
    "gps",
    "latitude",
    "longitude",
    "altitude",
    "location",
    "geotag",
    "geolocation",
    "address",
    "postal",
    "coordinate",
)
_LOCATION_KEYS = frozenset(
    {
        "lat", "lon", "lng", "long", "alt", "city", "state", "country", "sublocation",
        "countryname", "countrycode", "provincestate", "province",
        "zip", "zipcode", "timezone",
    }
)  # fmt: skip
# What separates a namespace from a field name: exiftool's "IPTC:City", Exiv2's "Xmp.photoshop.City", a path.
_KEY_SEPARATORS = re.compile(r"[:./]")


def drop_location(exif: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of *exif* without any field that says where the photo was taken, at any depth.

    Dropped: a key containing ``gps``, ``latitude``, ``longitude``, ``altitude``, ``location``, ``geotag``,
    ``address``, ``postal`` or ``coordinate`` (so ``GPSInfo``, ``GPSLatitude``, ``Address``, ``PostalCode``,
    ``Coordinates``), and a key whose field name is one of ``lat``, ``lon``, ``lng``, ``alt``, ``city``,
    ``state``, ``country``, ``sublocation``, ``countryname``, ``countrycode``, ``provincestate``, ``province``,
    ``zip``, ``zipcode`` or ``timezone``, bare or after a namespace (``IPTC:City``, ``Xmp.photoshop.City``,
    ``IPTC:PostalCode``).
    """
    kept: dict[str, Any] = {}
    for key, value in exif.items():
        flat = _flat_key(str(key))
        field = _flat_key(_KEY_SEPARATORS.split(str(key))[-1])
        if field in _LOCATION_KEYS or flat in _LOCATION_KEYS or any(part in flat for part in _LOCATION_KEY_PARTS):
            continue
        kept[key] = _without_location(value)
    return kept


def _flat_key(key: str) -> str:
    """*key* lowercased without separators, so ``GPS_Latitude`` and ``gps-latitude`` compare equal."""
    return re.sub(r"[_\-\s:./]", "", key.lower())


def _without_location(value: Any) -> Any:
    """A copy of *value* with :func:`drop_location` applied to every mapping in it, inside lists and tuples too."""
    if isinstance(value, dict):
        return drop_location(value)
    if isinstance(value, (list, tuple)):
        return type(value)(_without_location(item) for item in value)
    return copy.deepcopy(value)


@dataclass(frozen=True)
class ExportAsset:
    """The image a caption belongs to. ``sha256`` (of the image bytes) is the row's identity.

    ``exif`` may still hold location fields: they are dropped when the rows are built, never written.
    ``thumbnail_key`` is where a thumbnail lives in an object store, when one was uploaded.
    """

    sha256: str
    name: str
    uri: str | None = None
    width: int | None = None
    height: int | None = None
    exif: dict[str, Any] = field(default_factory=dict)
    thumbnail_key: str | None = None


@dataclass(frozen=True)
class DatasetRows:
    """One caption's rows, per table. ``as_dict()`` lists them in insert order."""

    asset: dict[str, Any]
    caption: dict[str, Any]
    variants: list[dict[str, Any]]
    fragments: list[dict[str, Any]]

    def as_dict(self) -> dict[str, list[dict[str, Any]]]:
        """The rows keyed by table name, in the order of :data:`TABLES`."""
        return {
            "asset": [self.asset],
            "caption": [self.caption],
            "caption_variant": self.variants,
            "caption_fragment": self.fragments,
        }


def _string_or_none(value: Any) -> str | None:
    """*value* as a string, or ``None`` when it is missing or blank."""
    text = str(value).strip() if value is not None else ""
    return text or None


def _source_buckets(buckets: dict[str, Any], source: str) -> Iterator[tuple[str, list[str]]]:
    """``(category, fragments)`` for one source of ``metadata.buckets``, skipping anything malformed.

    A source that is not a mapping is skipped, and so is a category that is not a list: a string would
    otherwise become one fragment per character. Only string fragments are kept.
    """
    per_source = buckets.get(source)
    if not isinstance(per_source, dict):
        return
    for category, items in per_source.items():
        if isinstance(items, list | tuple):
            yield category, [item for item in items if isinstance(item, str)]


def result_to_rows(
    asset: ExportAsset,
    result: CaptionResult,
    *,
    version: int = 1,
    lens_version: str | None = None,
    profile: dict[str, Any] | None = None,
) -> DatasetRows:
    """Build the rows for one caption of *asset*.

    *version* numbers the captions of one asset: writing the same asset and version again replaces that caption
    rather than adding one. *lens_version* defaults to the installed package's. *profile* is the target profile
    the caption was made with, when the caller has it (``CaptionResult`` does not carry it).
    """
    if lens_version is None:
        from argus_lens import __version__  # noqa: PLC0415 - avoid importing the package at module import

        lens_version = __version__
    exif = drop_location(asset.exif)
    key = {"asset_sha256": asset.sha256, "version": version}
    metadata = copy.deepcopy(result.metadata)
    refine = metadata.get("refine") if isinstance(metadata.get("refine"), dict) else {}
    subjects = metadata.get("subjects") if isinstance(metadata.get("subjects"), dict) else {}
    count = subjects.get("count")
    buckets = metadata.get("buckets") if isinstance(metadata.get("buckets"), dict) else {}
    fragments = [
        {**key, "source": source, "category": category, "position": position, "fragment": fragment}
        for source in ("tags", "prose")
        for category, items in _source_buckets(buckets, source)
        for position, fragment in enumerate(items)
    ]
    return DatasetRows(
        asset={
            "sha256": asset.sha256,
            "name": asset.name,
            "uri": asset.uri,
            "width": asset.width,
            "height": asset.height,
            "camera": _string_or_none(exif.get("camera")),
            "taken_at": _string_or_none(exif.get("taken_at")),
            "exif": exif,
            "thumbnail_key": asset.thumbnail_key,
        },
        caption={
            **key,
            "final_caption": result.final_caption,
            "selected_category": result.selected_category,
            "raw_tags": result.raw_tags,
            "raw_prose": result.raw_prose,
            "backend": result.backend_name,
            "lens_version": lens_version,
            "refine_model": _string_or_none(refine.get("model")),
            "subject_count": count if isinstance(count, int) and not isinstance(count, bool) else None,
            "profile": copy.deepcopy(profile) if profile else {},
            "removed_phrases": list(result.removed_phrases),
            "compaction_notes": list(result.compaction_notes),
            "metadata": metadata,
        },
        variants=[
            {**key, "variant": variant, "position": position, "caption": caption}
            for position, (variant, caption) in enumerate(result.caption_variants.items())
        ],
        fragments=fragments,
    )


def rows_to_result(caption: dict[str, Any], variants: list[dict[str, Any]]) -> CaptionResult:
    """Rebuild the ``CaptionResult`` a ``caption`` row and its ``caption_variant`` rows were made from.

    Variants come back in their original order whatever order the rows arrive in.
    """
    ordered = sorted(variants, key=lambda row: row["position"])
    return CaptionResult(
        final_caption=caption["final_caption"],
        caption_variants={row["variant"]: row["caption"] for row in ordered},
        selected_category=caption["selected_category"],
        removed_phrases=list(caption["removed_phrases"]),
        compaction_notes=list(caption["compaction_notes"]),
        raw_tags=caption["raw_tags"],
        raw_prose=caption["raw_prose"],
        backend_name=caption["backend"],
        metadata=copy.deepcopy(caption["metadata"]),
    )


def rows_to_results(
    captions: Iterable[dict[str, Any]], variants: Iterable[dict[str, Any]]
) -> Iterator[tuple[str, int, CaptionResult]]:
    """Yield ``(asset_sha256, version, CaptionResult)`` for each ``caption`` row, matched to its variant rows."""
    by_caption: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in variants:
        by_caption.setdefault((row["asset_sha256"], row["version"]), []).append(row)
    for caption in captions:
        key = (caption["asset_sha256"], caption["version"])
        yield (*key, rows_to_result(caption, by_caption.get(key, [])))
