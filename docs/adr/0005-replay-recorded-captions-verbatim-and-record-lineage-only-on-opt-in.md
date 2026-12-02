---
status: accepted
date: 2026-07-19
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [replay, lineage, cortex]
---

# 0005. Replay recorded captions verbatim, never fall back to a live model, and record lineage only on opt-in

## Context and problem

A GPU-free demo wanted to replay captions recorded in the cortex lineage store instead of running a model; without a
replay backend it had to point lens at a cloud OpenAI-compatible endpoint, "which works but is a live model call, not a
replay" (#45). #46 added the `replay` backend: given an image it returns the recorded caption "without loading a
model", keyed on the sha256 of the original file bytes, the content key cortex de-duplicates `source_asset` on
(`src/argus_lens/backends/replay.py`).

Nothing in the suite wrote those rows. Lens's replay, argus-lightbox and the demo tape all read the cortex
`source_asset → caption` rows, and "Lens is the stage that produces captions" (#76). #76 made lens record them.

## Decision drivers

- A replay must be the captured output, not a re-derivation: profile knobs "can't re-mangle captured output. That
  verbatim return is what makes it a true replay" (#46).
- "every image the demo serves is in the tape, so a miss is a real error rather than something to paper over with a
  live model" (`src/argus_lens/backends/replay.py`).
- "A replay host reads that same URL and must never write into the tape it serves" (#76).
- "Frigate snapshots don't belong in a training tape" (#76).
- "a database blip never fails a captioning run" (`src/argus_lens/lineage.py`).

## Considered options

1. **Return the recorded `CaptionResult` verbatim; a miss is `ReplayMiss`.** Chosen in #46.
2. **Re-run assembly on the recorded raw output.** Rejected: profile knobs would re-mangle the captured output (#46).
3. **Fall back to a live model on a miss.** Rejected (#46).
4. **Read through the `argus-cortex` package's store layer.** Not used: replay reads "the documented lineage schema
   directly — **no `argus-cortex` dependency**", because "the suite's direction is cortex → lens, never the reverse"
   (#46). When #56 made `argus-cortex` a base dependency, "replay still reads the lineage schema directly".
5. **Turn recording on whenever `CORTEX_PG_URL` is set.** Rejected: "the URL alone is not enough", because a replay
   host reads the same URL (#76).

## Decision

- `ReplayBackend` looks up the newest caption by sha256, falling back to the asset `uri`, with one `SELECT` against
  `CORTEX_PG_URL`, and the engine returns it verbatim, bypassing assembly (#46;
  `tests/test_replay_backend.py::test_lookup_by_sha256_returns_recorded_result_verbatim`).
- An unrecorded image raises `ReplayMiss`: a 404 on `/caption`, never a live model
  (`tests/test_replay_backend.py::test_engine_raises_replay_miss_for_unknown_asset`). In batch, stream and directory
  runs a miss is a per-image error and the rest continue (#49).
- `LineageRecorder` (`src/argus_lens/lineage.py`) records each live caption only with `LENS_RECORD_LINEAGE=1` and
  `CORTEX_PG_URL`; the flag without the URL, or an unparseable value, is a startup error (#76). It never records
  replayed captions, `/v1` router captions or pre-decoded PIL inputs, and a failed write is logged while the caption is
  still returned (#76; `tests/test_lineage.py::test_recorder_from_env_is_opt_in`, `::test_replay_never_records`,
  `::test_a_failed_write_never_fails_the_caption`, `::test_server_records_captions_but_not_the_v1_router`).
- Writing does use `argus_cortex.store` (`Caption.from_caption_result()`, #76; `CLAUDE.md` "Conventions"), per [cortex
  ADR-0002](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0002-share-code-through-cortex-and-talk-over-http.md).

## Consequences

- Good: replay needs no model, no GPU and no external API (#46).
- Good: lens writes the tape that replay and lightbox read, keyed on the sha256 replay looks up (#76).
- Bad: a pre-decoded PIL input has no original-bytes sha256, so replay can't key it (a clean miss) and recording skips
  it (#46, #76).
- Bad: cortex's `record_asset` overwrote `source_asset.metadata` on conflict, so a later lens write could wipe another
  writer's provenance; "The fix belongs in cortex" (#76).
- Bad: replay's reader is coupled to the lineage schema itself, so a schema change in cortex needs a matching change
  here (`src/argus_lens/backends/replay.py`, "only relies on the documented, stable lineage schema").

## When to revisit

Not recorded.

## Sources

- #45 (issue: a replay backend with no live model); #46 (replay, verbatim return, `ReplayMiss`, schema-only reads);
  #49 (per-image misses in batch, stream and directory runs); #56 ("replay still reads the lineage schema directly");
  #76 (lineage recording, opt-in flag, what is never recorded).
- `src/argus_lens/backends/replay.py`, `src/argus_lens/lineage.py` (module docstrings); `docs/replay.md`.
- `CLAUDE.md` "Must never happen" (Backends: replay and lineage rows) and "Conventions" (replay and lineage writing).
