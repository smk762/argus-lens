---
status: accepted
date: 2026-04-17
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [sidecars, xmp, filesystem]
---

# 0002. Write captions as sidecars next to the image, and never overwrite one silently

## Context and problem

Lens has written its captions as `.txt` sidecars since its first commit ("Exporters: .txt sidecars, JSON, JSONL, CSV",
`6ee07ad`). The sidecar holds `final_caption` and is named `<image_stem>.txt`, next to the source image
(`docs/caption-result.md`; `CLAUDE.md` "What this is"; `docs/docker.md`, `LENS_SOURCE_PATH`). Trainers and photo
libraries read files beside the image, so the file name is the link between caption and image.

That name drops the extension, so two images can map to one sidecar (`IMG_1.jpg` and `IMG_1.png`), and a second caption
would replace the first (`_drop_sidecar_collisions` in `src/argus_lens/engine.py`). A sidecar may also already exist:
a caption someone kept, or an `.xmp` holding Lightroom ratings, GPS, develop settings or curator face regions (#56).

## Decision drivers

- A same-stem collision was silently overwriting captions in the batch endpoints, found in the v0.3.0 release review
  (`569ab05`, "review findings on PR #26").
- `caption_directory` must not redo images that already have a caption: it has filtered out images with an existing
  `.txt` unless `overwrite` is set since `6ee07ad`.
- Photo libraries keep their own data in `.xmp` sidecars, and an early `XmpSink` clobbered it (`41e425f`).
- Curator writes the same XMP, so the writer belongs in cortex: lens's XMP moved onto `argus_cortex.xmp`, "the shared
  implementation added in smk762/argus-cortex#12" (#56), per [cortex
  ADR-0002](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0002-share-code-through-cortex-and-talk-over-http.md).

## Considered options

For a same-stem collision:

1. **Report it, never overwrite.** Chosen in `569ab05`.
2. **Let the later caption win.** The behaviour before `569ab05`, which replaced it: collisions "are reported instead of
   silently overwritten".

For an existing `.xmp`:

1. **Merge.** Replace only `dc:subject` and `dc:description` and keep every other property; chosen in #56.
2. **Replace it.** The original `XmpSink` behaviour, replaced in `41e425f` because it clobbered "ratings, GPS, develop
   settings, existing keywords".
3. **Refuse to write** (`FileExistsError`, a per-image error unless `xmp_overwrite`). Chosen in `41e425f`, replaced by
   merge in #56. Replace stays available as `xmp_overwrite: true` (#56).

## Decision

- **Batch endpoints.** `/caption/folder` and `/caption/manifest[/stream]` report a sidecar stem collision as a
  per-image error (`569ab05`; `tests/test_folder_endpoints.py::test_caption_folder_reports_sidecar_stem_collision`,
  `tests/test_manifest_endpoint.py::test_manifest_reports_sidecar_stem_collision`).
- **`export_txt`** checks every name before writing and refuses names that share a sidecar, writing nothing
  (`dd96938`, #129; `tests/test_export_txt.py::test_names_sharing_a_sidecar_raise_and_write_nothing`). It also refuses
  a name that escapes its output directory (#109).
- **`caption_directory`** keeps the first image (sorted) per sidecar and skips each later one with a
  `caption_sidecar_collision_skipped` warning; it still skips images with an existing `.txt` unless `overwrite`
  (`dd96938`, #129; `tests/test_engine_core.py::test_directory_still_skips_existing_sidecars`).
- **XMP** goes through `argus_cortex.xmp` via `XmpSink` and merges by default; an unparseable existing sidecar is a
  per-image `xmp sidecar unreadable` error and is left untouched (#56;
  `tests/test_connectors.py::test_xmp_sink_merges_into_existing_sidecar`,
  `::test_xmp_sink_leaves_unreadable_sidecar_untouched`). A source scan stops lens growing its own XMP writer
  (`tests/test_shared_modules.py`, #132).

## Consequences

- Good: no batch loses a caption to a name clash, and a library's own XMP data survives a caption run (#56).
- Bad: #56 changed the endpoints' `xmp_overwrite` default from `true` to `false`, a behaviour change for callers.
- Bad: in `caption_directory` a collision is a logged skip, not an error in the results (`dd96938`).
- The endpoints have no auth, so anyone who reaches the port can write sidecars into the source root (`CLAUDE.md`
  "Conventions"); confining paths to the source root is a separate rule (`569ab05`, #109).

## When to revisit

Not recorded.

## Sources

- `6ee07ad` (`.txt` sidecar exporter; `caption_directory` skips existing sidecars unless `overwrite`).
- `569ab05` (v0.3.0 release review: collisions reported, not overwritten).
- `41e425f`, merged in #17 (`XmpSink` stops clobbering); #56 (XMP through `argus_cortex.xmp`, merge by default);
  smk762/argus-cortex#12.
- `dd96938`, merged in #129 (`caption_directory` collision skip, `export_txt` guard); #109 (`export_txt` path guard);
  #132 (`test_shared_modules`).
- `CLAUDE.md` "Must never happen" (Sidecars rows) and "What this is"; `docs/caption-result.md`; `docs/immich.md`.
