# Dataset export to Postgres

Lens can write captions to Postgres as a small relational dataset, so they can be queried with SQL
(issue [#161](https://github.com/smk762/argus-lens/issues/161)). The file exporters (txt, JSON/JSONL, CSV) are
unchanged.

This is not the cortex lineage store. Lineage (`LENS_RECORD_LINEAGE=1`) is the replay tape: one `caption` row with
its variants in a JSON column, in `public`. The dataset export is normalised for querying and lives in its own
`lens` schema, so both can share a database.

## Install

```bash
pip install "argus-lens[postgres]"   # psycopg only
```

Any PostgreSQL 13+ works.

## Use

```python
from argus_lens.exporters.dataset import ExportAsset, result_to_rows
from argus_lens.exporters.postgres import PostgresDatasetExporter

with PostgresDatasetExporter("postgresql://user:pass@localhost/db") as exporter:
    exporter.ensure_schema()
    asset = ExportAsset(sha256=sha256_of_the_image_bytes, name="IMG_1.jpg", width=1024, height=768, exif=exif)
    exporter.write(result_to_rows(asset, result, version=1))

    for sha256, version, result in exporter.read_results():
        ...
```

`result_to_rows` has no database dependency: it turns a `CaptionResult` into plain row dicts. A writer only moves
rows, so every write path produces the same data.

## Schema

All tables are in the `lens` schema.

| Table | Key | Holds |
|---|---|---|
| `asset` | `sha256` | One row per image: `name`, `uri`, `width`, `height`, `camera`, `taken_at`, `exif` (JSON), `thumbnail_key`. |
| `caption` | `asset_sha256`, `version` | `final_caption`, `selected_category`, `raw_tags`, `raw_prose`, `backend`, `lens_version`, `refine_model`, `subject_count`, and JSON columns `profile`, `removed_phrases`, `compaction_notes`, `metadata`. |
| `caption_variant` | `asset_sha256`, `version`, `variant` | One row per variant (`identity`, `wardrobe`, `pose_composition`, `setting`, `lighting`, `action`, `training`, `training_prose`, `zeroshot`): `caption`, and `position` for the original order. |
| `caption_fragment` | `asset_sha256`, `version`, `source`, `category`, `position` | One row per fragment of `metadata.buckets`: `source` is `tags` or `prose`, `category` a category name or `unclassified`. |

Notes:

- **`caption.metadata` is the whole `CaptionResult.metadata`**, so a re-read rebuilds the result exactly. The
  fragment rows repeat `metadata.buckets` in a form SQL can filter on. They are derived and never read back.
- **`subject_count`, `refine_model`, `camera` and `taken_at` are copies** of `metadata.subjects.count`,
  `metadata.refine.model` and the EXIF fields, lifted into columns for filters and aggregates. They are `NULL` when
  the source has no value.
- **Location is never written.** EXIF keys containing `gps`, `latitude`, `longitude`, `altitude`, `location` or
  `geotag`, and the bare keys `lat`, `lon`, `lng`, `alt`, `city`, `state`, `country` and `sublocation`, are dropped
  at any depth before a row is built.
- **`profile`** is the target profile the caption was made with. `CaptionResult` does not carry it, so it is `{}`
  unless the caller passes `profile=`.

## Idempotence

A caption is identified by its asset's sha256 and a `version` the caller chooses. Writing the same asset and
version again replaces that caption: its variant and fragment rows are deleted and rewritten in the same
transaction, so a repeated or retried export never duplicates a row or leaves a stale one. Other versions of the
asset are untouched. One caption is one transaction: if the database refuses any row, none of that caption is
written.

## Tests

The row layer is tested everywhere. The database tests need a PostgreSQL and skip without one:

```bash
docker run -d --rm --name lens-pg-test -p 127.0.0.1:55432:5432 -e POSTGRES_PASSWORD=lens postgres:16-alpine
LENS_TEST_PG_URL=postgresql://postgres:lens@127.0.0.1:55432/postgres \
  uv run --no-sync pytest tests/test_dataset_export.py -q
```

They create and drop the `lens` schema in that database.
