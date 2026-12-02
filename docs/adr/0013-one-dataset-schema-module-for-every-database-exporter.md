---
status: accepted
date: 2026-11-29
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [exporters, schema, postgres, supabase]
---

# 0013. Keep one dataset schema module that every database exporter writes

## Context and problem

Lens's exporters wrote captions only to files, so an agent could not query a captioned dataset (#161). #161 proposed
a Postgres exporter and an eval of whether agents answer questions about it correctly. Its reshaping comment split the
work into two write paths, plain Postgres and the `supabase-py` client, whose round trips "must agree", with the rule
that "lens must not depend on Supabase" (#161, "Reshaping", Part 1).

Two write paths, plus a migration for the Supabase project, could each grow their own idea of the tables.

## Decision drivers

- Lens itself doesn't depend on Supabase (#161, "Constraints").
- The two paths must not drift apart on schema (#163, "What it adds").
- One caption is one transaction (#163), and a replayed write must not duplicate a variant row (#161 reshaping; #164).
- A change subscriber must see every row exactly once across a reconnect (#161 reshaping, "Acceptance, added").
- In the agent-query eval, `COMMENT ON` docs plus a skill file took `qwen3:8b` from 38% to 68% and cut a capable
  model's cost per answer by 60% (`docs/supabase-writeup.md` "Results"; #173).

## Considered options

1. **One DB-free module that turns a `CaptionResult` into rows and back and holds the DDL; writers only move rows.**
   Chosen (#163).
2. **Writing a caption through the client's table interface.** Dropped: each request is its own transaction, so a
   caption "could stop half-way"; replaced by one `lens.write_captions` call (#164).
3. **The Realtime socket alone as the change feed.** Rejected: nothing is replayed after a reconnect, and `SUBSCRIBED`
   arrives before Postgres changes flow (#167, "Why a feed table").
4. **`vecs` for embeddings.** Rejected for plain SQL: its own schema could not reference a caption or share the
   grants, it is sync only, and its quickstart failed on a clean install (#169).

## Decision

- `src/argus_lens/exporters/dataset.py` is the one schema: it has no database dependency, turns results into rows and
  back, and holds the DDL (`SCHEMA_STATEMENTS`, `VECTOR_STATEMENTS`, `COMMENT_STATEMENTS`,
  `VECTOR_COMMENT_STATEMENTS`). `exporters/postgres.py` and `exporters/supabase.py` only move its rows (#163; #164).
- Tables live in a `lens` schema, because cortex's lineage store owns `caption` and `source_asset` in `public` (#163).
  `asset` is keyed by the sha256 of the image's bytes; writes are idempotent per sha256 and caption version; EXIF
  location fields are dropped at any depth (#163). A thumbnail is stored under the sha256 of its bytes and named by
  `asset.thumbnail_key` (#166).
- The Supabase migration is generated from the same Python DDL by `migration_sql()`, and
  `tests/test_supabase_export.py::test_checked_in_migration_is_the_generated_one` fails if the checked-in file differs
  (#164).
- `lens.caption_change` records each caption write or delete from a trigger; a transaction-level advisory lock taken
  before the identity value makes `seq` follow commit order, so caption writes are serialised (#167;
  `dataset.py` `record_caption_change`).
- Embeddings sit in a separate table outside the base schema, so Postgres without pgvector still holds captions; lens
  stores vectors it is handed and computes none (#169).
- Table and column comments ship with the schema on both paths and in the migration, so any MCP client sees them
  through `list_tables` (#173; `docs/supabase-writeup.md` "What to do with it").

## Consequences

- Good: both paths, sync and async, read back what the other wrote (#164); a forced retry leaves row counts unchanged
  (#164); the feed delivered every change once across a dropped connection (#167).
- Bad: caption writes are serialised by the lock (#167, "Behaviour to review"); the feed is never trimmed (#167).
- Bad: CI runs only the fake-client tests; the database and stack tests skip without a Postgres or the local stack
  (#163; #164).
- Bad: search is exact, with no approximate index until a model is chosen (#169).

## When to revisit

An HNSW index once an embedding model is chosen, since it needs a fixed dimension per model (#169). Otherwise not
recorded.

## Sources

- #161 and its reshaping comment (two paths, no Supabase dependency, acceptance).
- #163 (the schema module, `lens` schema, sha256 keys, idempotence, location dropping).
- #164 (Supabase path, generated migration and drift test, one-call writes).
- #166 (thumbnails keyed by content sha256); #167 (change feed, advisory lock); #169 (pgvector, `vecs` compared).
- #170 and `docs/supabase-writeup.md` (the agent-query eval); #173 (comments ship with the schema).
- `docs/dataset-export.md`; `src/argus_lens/exporters/dataset.py`.
