# Dataset export to Postgres

Lens can write captions to Postgres as a small relational dataset, so they can be queried with SQL
(issue [#161](https://github.com/smk762/argus-lens/issues/161)). The file exporters (txt, JSON/JSONL, CSV) are
unchanged.

This is not the cortex lineage store. Lineage (`ARGUS_LENS_RECORD_LINEAGE=1`) is the replay tape: one `caption` row with
its variants in a JSON column, in `public`. The dataset export is normalised for querying and lives in its own
`lens` schema, so both can share a database.

## Install

```bash
pip install "argus-lens[postgres]"   # psycopg only
```

Any PostgreSQL 14+ works (the change feed's `CREATE OR REPLACE TRIGGER` needs 14).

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
- **Location is never written.** EXIF keys containing `gps`, `latitude`, `longitude`, `altitude`, `location`,
  `geotag`, `address`, `postal` or `coordinate`, and keys whose field name is `lat`, `lon`, `lng`, `alt`, `city`,
  `state`, `country`, `sublocation`, `countryname`, `countrycode`, `provincestate`, `province`, `zip`, `zipcode`
  or `timezone`, bare or namespaced (`IPTC:City`, `Xmp.photoshop.City`, `IPTC:PostalCode`, `XMP:Address`), are
  dropped at any depth before a row is built. That scrub is `asset.exif` only. `caption.metadata` is the caption
  result (subjects, refine, buckets), not a copy of the EXIF, and is stored as the caption produced it.
- **`asset.name` is not unique.** Two different images can share a file name; `sha256` is the identity.
- **Every table and column carries a `COMMENT ON`** saying what it holds and how to filter it (which version
  is the first caption, which rows are tags and which prose). `psql`'s `\d+` shows them, and so does Supabase's
  MCP server, so an agent querying the dataset reads them. In the [agent-query eval](supabase-writeup.md) they
  and a short skill file raised a small model's success from 38% to 68% and cut a capable model's cost per
  answer by 60%.
- **`profile`** is the target profile the caption was made with. `CaptionResult` does not carry it, so it is `{}`
  unless the caller passes `profile=`.

## Idempotence

A caption is identified by its asset's sha256 and a `version` the caller chooses. Writing the same asset and
version again replaces that caption: its variant and fragment rows are deleted and rewritten in the same
transaction, so a repeated or retried export never duplicates a row or leaves a stale one. Other versions of the
asset are untouched. One caption is one transaction: if the database refuses any row, none of that caption is
written.

## Through Supabase

`exporters.supabase` writes the same rows through [`supabase-py`](https://github.com/supabase/supabase-py), for a
`supabase.Client` or a `supabase.AsyncClient`:

```bash
pip install "argus-lens[supabase]"
```

```python
from supabase import create_client
from argus_lens.exporters.supabase import SupabaseDatasetExporter

exporter = SupabaseDatasetExporter(create_client(url, secret_key))
exporter.write(result_to_rows(asset, result))
```

`AsyncSupabaseDatasetExporter` has the same methods, awaited, and takes the client from `await acreate_client(...)`.

The project needs the `lens` schema before the API will serve it. `exporters.supabase.migration_sql()` is that
migration: the tables above, the `lens.write_captions` function, and access for the API roles. The schema must be
listed in the project's exposed schemas. Only the secret (service-role) key can reach the dataset: row level
security is on with no policies, and nothing, including the function, is granted to the publishable key.

How this path works:

- **A write is one function call.** The client's table interface runs each request in its own transaction, so a
  caption written through it (asset, caption, variants, fragments) could stop half-way. The exporter calls
  `lens.write_captions` through `rpc()` instead: one request, one transaction. `write_many` sends `batch` captions
  per call (default 100). If the database refuses any row, nothing from that batch is written, and a refused
  rewrite leaves the old caption whole. This matches the plain-Postgres path, which writes a caption in one
  transaction.
- **Transport failures are retried.** A timeout or dropped connection during a write is sent again, up to
  `attempts` times (default 3). The server may already have applied the lost request; replaying it leaves the
  dataset as it was, because the function upserts on the primary keys and replaces each caption's variant and
  fragment rows. It does not leave the change feed as it was: each caption in the replayed batch is a write again,
  and gets a second `write` row in `lens.caption_change` (see [Changes as they happen](#changes-as-they-happen)).
  An error the API returns (a constraint, a missing table) is never retried.
- **Reads are paged.** The API caps a response at 1000 rows by default and does not say when it has cut one short,
  so `read_rows` reads `chunk` rows at a time (default 500), ordered by primary key.

The same dataset written by either path reads back identically through either path; the tests check this in
both directions.

### Thumbnails

`exporters.supabase_storage` puts thumbnails in a Storage bucket and `asset.thumbnail_key` records where:

```python
import dataclasses
from argus_lens.exporters.supabase_storage import SupabaseThumbnailStore

store = SupabaseThumbnailStore(client)   # bucket "lens-thumbnails"
store.ensure_bucket()
key = store.put(thumbnail_bytes, "image/webp")
exporter.write(result_to_rows(dataclasses.replace(asset, thumbnail_key=key), result))
```

`AsyncSupabaseThumbnailStore` has the same methods, awaited.

- **The key is the sha256 of the bytes that are stored**, the content key cortex's blob store uses. `put` re-encodes
  a readable image without EXIF, XMP or other metadata, so a geotagged source does not leave GPS in the bucket.
  Equal stored thumbnails share one object, and an object never changes.
- **An upload is safe to repeat.** Bytes that are already stored are answered with a 409, which `put` treats as
  success; nothing is overwritten. Transport failures are retried as for writes.
- **Upload first, then write the row**, so a row never names a missing object.
- **A write without a key keeps the recorded one.** A write replaces the asset row's other columns, but a
  `thumbnail_key` of `None` leaves the stored key as it was, on both write paths, so re-exporting captions without
  the thumbnail does not unlink it. A new key replaces the old one. To clear the column, update it in SQL. The
  object stays in the bucket either way.
- **The bucket is private**, limited to WebP, JPEG and PNG up to 5 MiB. Only the secret key reads or writes it.

### Changes as they happen

Every caption write or delete appends a row to `lens.caption_change` (`seq`, `asset_sha256`, `version`, `op`),
through a trigger, on either write path. `seq` follows commit order, so a reader that remembers the last `seq`
it handled can always ask for "everything after it" and miss nothing. A repeated write is a write, and is
recorded again. To keep that order, caption writes are serialised: one writer's transaction at a time.

An `UPDATE` that moves a caption to another key (`asset_sha256`, `version`) is recorded as a `delete` of the old key
followed by a `write` of the new one. Its variants, fragments and embeddings move with it: their foreign keys
cascade on update as well as on delete. Neither exporter moves keys; this is for SQL run by hand. A database made
before the cascade gets it from `ensure_schema()`, or on Supabase by applying the migration again.

`exporters.supabase_realtime` follows the feed through Supabase Realtime:

```python
from argus_lens.exporters.supabase_realtime import CaptionChangeSubscriber

subscriber = CaptionChangeSubscriber(async_client)      # only changes from now on; after=0 replays the feed
async for change in subscriber.changes():
    ...                                                 # change.seq, .asset_sha256, .version, .op
```

Each feed row is yielded exactly once, in order, including across a dropped connection. That is once per
`seq`, not once per distinct caption state: a repeated or replayed write has its own `seq`, so a consumer that
re-embeds or re-exports on every `write` should compare the caption with what it last handled, or tolerate doing
the work twice. Realtime does not replay
what a client missed, and it reports a subscription as ready before it is sending changes, so the subscriber
treats the socket as a wake-up only and reads the feed table whenever something may have been missed: on
joining, when the server confirms the Postgres subscription, when an event is not the next `seq`, and every
`poll_interval` seconds (default 30). Save `subscriber.cursor` and pass it as `after` to resume later.

It is async only: `supabase-py`'s sync client has no Realtime. Without Supabase, poll the same table with
`PostgresDatasetExporter.read_changes(after)`.

### Embeddings

With pgvector, a caption can carry embeddings in `lens.caption_embedding` (`asset_sha256`, `version`, `model`,
`embedding`), and both exporters can store and search them:

```python
from argus_lens.exporters.dataset import embedding_row

exporter.write_embeddings([embedding_row(asset.sha256, 1, "my-model", vector)])
exporter.nearest(query_vector, "my-model", k=10)   # [{"asset_sha256", "version", "distance"}, ...]
```

- **lens does not compute embeddings.** It stores the vectors it is handed, under the name of the model that
  made them, as cortex's vector store does.
- **One row per caption and model.** Writing it again replaces it. It needs its caption to exist and is deleted
  with it.
- **An embedding is valid only for the text it was computed from.** Rewriting a caption under the same key with a
  different `final_caption` deletes its embeddings (a trigger, `lens.drop_stale_embeddings`), so a search never
  ranks it by its old text. The change feed's `write` row for that caption is the cue to embed it again. Writing
  the same text again keeps them. A database set up before this trigger existed gets it from
  `ensure_vector_schema()`, or on Supabase by applying the migration again (every statement in it is repeatable).
- **Search is exact, by cosine distance**, closest first, through one SQL function (`lens.match_captions`) that
  both paths call, so they return the same answer. There is no approximate index yet: every search reads all of
  that model's rows, which is fine for thousands and will not be for millions.
- **Models of different sizes share the table.** All vectors of one model must have the same length; a query of
  another length is an error.
- **Values are stored in single precision**, so they come back rounded to float32.
- **On Supabase the search function is callable by the secret key and by the MCP server's read-only role**
  (`supabase_read_only_user`), which can already read every table. The publishable key cannot call it.

On plain Postgres call `PostgresDatasetExporter.ensure_vector_schema()` once; it needs the pgvector extension to
be installable. On Supabase the migration creates it. The `vecs` library was tried as an alternative and not
used: see entries 30 and 31 of the friction log.

### Local stack

Everything runs against a local stack. There is no hosted project, and no key or project ref belongs in the repo.

```bash
make supabase-start    # Docker + Node; applies supabase/migrations
make test-supabase     # the exporters' and the thumbnail store's tests, sync and async, against the stack
make supabase-stop
```

Left to itself, the CLI publishes the stack on every network interface, Docker's published ports are not covered
by `ufw`, and the stack accepts the stock postgres login and the secret key. So `make supabase-start`,
`supabase-start-mcp` and `supabase-reset` refuse to run unless `SUPABASE_NETWORK` names a Docker network pinned to
one address. Create it once, for loopback or the one address you mean to serve on:

```bash
docker network create -o com.docker.network.bridge.host_binding_ipv4=127.0.0.1 lens-local
SUPABASE_NETWORK=lens-local SUPABASE_SERVICES_HOSTNAME=127.0.0.1 make supabase-start
```

`SUPABASE_SERVICES_HOSTNAME` is needed for `make test-supabase` too. To start the stack on every interface anyway,
for a machine with no network you need to keep it off, set `SUPABASE_PUBLISH_ALL=1` and also
`SUPABASE_PUBLISH_ALL_ACK=stock-credentials-on-lan`; the first alone is refused. The target then warns that the
secret (service-role) key, which bypasses RLS, and the stock postgres login are reachable from every network the
host is on.

`supabase/config.jsonc` lists `lens` in the API's schemas. `supabase/migrations/` holds the output of
`migration_sql()`, and a test fails if the two differ. What using the platform from Python was like is logged in
[supabase-friction-log.md](supabase-friction-log.md).

## Tests

The row layer is tested everywhere. The database tests need a PostgreSQL and skip without one:

```bash
docker run -d --rm --name lens-pg-test -p 127.0.0.1:55432:5432 -e POSTGRES_PASSWORD=lens postgres:16-alpine
LENS_TEST_PG_URL=postgresql://postgres:lens@127.0.0.1:55432/postgres \
  uv run --no-sync pytest tests/test_dataset_export.py -q
```

They create the `lens` schema in that database if it is missing, and empty its tables.
