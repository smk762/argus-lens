---
status: accepted
date: 2026-12-12
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [immich, write-back]
---

# 0021. Never replace an Immich description lens did not write, unless asked

## Context and problem

`POST /immich/caption/stream` with `write_back: true` set each asset's description with `PUT /api/assets/{id}`
without reading it first, so a description a person wrote was replaced by lens's caption (#256). It also captioned
every asset of the album on every run, and nothing captioned new uploads.

[ADR 0002](0002-write-captions-as-sidecars-that-never-overwrite-silently.md) already holds lens to "never overwrite
one silently" for `.txt` and `.xmp` sidecars. The Immich write-back had no such rule.

## Decision drivers

- A photo library's descriptions are the owner's words. Losing one to a batch run can't be undone from lens.
- Other tools that caption an Immich library skip described assets, keep human text, or mark their own captions
  (#256 lists them). Immich itself has no captioning.
- A caption costs GPU time, so a re-run over a large album should pay only for what is new.
- Immich ignores a field it does not know, so a rule that reads "no description" from a missing field would
  overwrite. The rule has to rest on something Immich said.

## Considered options

How lens tells its own description from a person's:

1. **A marker tag on the asset** (`argus-lens`). Chosen: the description stays clean text that Immich searches
   and shows, and the tag also lets a person filter lens's captions.
2. **Markers inside the description** (`[AI]...[/AI]`), keeping human text outside the block. Rejected: the
   markers show in Immich's UI and in every export of the description, and lens would have to parse text a person
   may have edited.
3. **No distinction; skip every described asset.** Rejected: there would be no way to refresh lens's own captions
   after a model change short of overwriting a person's too.

What `write_back` does by default:

1. **Write where there is no description, and replace a description lens wrote** (`refresh`). Chosen: a repeat
   run brings lens's own captions up to date and still never touches a person's.
2. **Write only where there is no description** (`missing`). The first default, changed before release: a client
   that re-captions an album would have had to ask for `refresh` to see any change.
3. **Keep overwriting, with an opt-in to skip.** Rejected: the destructive behaviour would stay the default.

How new uploads get captioned (#256 asked whether this belongs in the server or a scheduled job):

1. **A library scope on the same endpoint, called by a scheduler.** Chosen: `library: true` with `since`, and
   `write_back_mode: missing` makes a repeat run cost only the new assets.
2. **A watcher inside the server.** Not built: lens is a GPU tenant that argus-iris unloads when idle, and a
   poller would hold state and a schedule the server has no place for. Revisit with Immich's plugin system.

## Decision

- `write_back_mode` on `/immich/caption/stream`: `missing` writes only to an asset with no description;
  `refresh` (default) also replaces a description lens wrote; `overwrite` writes to every asset, as before. An unknown
  mode is a `422`.
- Every write-back that sets a description also attaches the Immich tag `argus-lens` (`connectors.immich.LENS_TAG`).
  A described asset carrying it is lens's; without it, a person's.
- The asset is read (`ImmichSource.asset_state`, `GET /api/assets/{id}`) before it is fetched or captioned. A
  kept asset is a `{skipped: <why>}` progress line and costs no caption; the `complete` line gains `skipped`.
  An answer without `exifInfo`, or a failed read, is an error line and nothing is written. `overwrite` reads
  nothing.
- That read is stale by the time the caption is ready, so the same rule is applied again immediately before
  `PUT /api/assets/{id}`. A description that appeared, or a lens tag that was removed, during the caption is
  not written; the line is `skipped` and still carries the caption that was computed. A failed re-read writes
  nothing. `overwrite` still reads nothing.
- With `write_back` off nothing is written, so the mode does not apply and every asset is captioned.
- The scope is one of `album_id` or `library: true`, never inferred: a missing or empty album is a `400`, not the
  whole library. `since` (ISO 8601) limits a library run to assets updated after it.
- `ImmichSink.write` (the Python API) is unchanged: a caller that uses it directly decides for itself.
- Checked by `test_immich_endpoints::test_immich_write_back_keeps_a_description_unless_the_mode_allows_it`,
  `::test_immich_write_back_never_writes_when_the_description_cannot_be_read` and
  `::test_immich_caption_scope_must_be_one_album_or_the_library`.

## Consequences

- Good: a description lens did not write survives a write-back unless the request says `overwrite`.
- Good: a nightly `{"library": true, "write_back": true, "write_back_mode": "missing"}` captions only what has no
  description yet.
- Bad: with the default, a repeat run captions every asset lens described again. A scheduled run should send
  `missing`, or `since`.
- Bad: `write_back: true` no longer replaces a person's description. A client that relied on that (argus-studio's
  Immich tab) must send `write_back_mode: overwrite`.
- Bad: descriptions written by lens before this change carry no `argus-lens` tag, so they read as a person's.
  One `overwrite` run over such an album re-captions and marks them.
- Bad: a person who edits a lens caption keeps the tag, so `refresh`, the default, replaces the edit. Removing
  the tag from the asset protects it, and so does `missing`.
- Bad: every write-back adds one tag to the library, and one extra read per asset in `missing` and `refresh`.

## When to revisit

When Immich's plugin system can install a plugin that triggers on upload, or if Immich gains a field for the
source of a description.

## Sources

- #256; ADR 0002.
- `src/argus_lens/connectors/immich.py` (`LENS_TAG`, `asset_state`, `list_library_assets`),
  `src/argus_lens/server.py` (`immich_caption_stream`).
