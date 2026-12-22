# Immich

Immich is strong at CLIP search and faces but weak at descriptive keywords and captions -- the gap Argus Lens fills. Immich has no in-process ML plugin hook, so Argus Lens runs as a companion service: pull assets via the Immich API, caption them, and push keywords + description back.

Create an API key in Immich under Account Settings -> API Keys, then:

```python
from argus_lens import ArgusLens
from argus_lens.connectors import ImmichSink, ImmichSource
from argus_lens.connectors.immich import LENS_TAG

IMMICH_URL = "http://immich.local:2283"
API_KEY = "..."

source = ImmichSource(IMMICH_URL, API_KEY)
sink = ImmichSink(IMMICH_URL, API_KEY)
engine = ArgusLens(backend="hybrid")

# Pass `since` (ISO 8601) to only process assets changed after your last run.
for ref in source.list_assets(since="2026-07-01T00:00:00Z"):
    # Keep a description a person wrote: replace only an empty one or one lens wrote (tagged `argus-lens`).
    state = source.asset_state(ref)
    if state["description"] and LENS_TAG not in state["tags"]:
        continue
    result = engine.caption(source.fetch_image(ref))
    keywords = [t.strip() for t in result.raw_tags.split(",") if t.strip()]
    # training_prose is the sentence caption. A tagger-only backend has no prose, and
    # training_prose then falls back to the shuffled training list: use identity instead.
    variants = result.caption_variants
    description = (
        variants["identity"]
        if variants["training_prose"] == variants.get("training")
        else variants["training_prose"]
    )
    # Captioning takes a while: re-check right before writing so a person's edit isn't overwritten.
    state = source.asset_state(ref)
    if state["description"] and LENS_TAG not in state["tags"]:
        continue
    # The tag marks the description as lens's, so the next run may replace it.
    marker = [LENS_TAG] if description else []
    sink.write(ref, keywords=[*keywords, *marker], description=description)
```

Keywords are upserted as Immich tags (existing tags are reused) and attached to the asset; the description lands in the asset's description field, both searchable in the Immich UI. The loop does what the server's default `refresh` mode does (below). `ImmichSink.write` itself checks nothing: it replaces the description of any asset it is given, so drop the `asset_state` check only to overwrite every description, a person's included (`overwrite`). Tag writes are idempotent.

## Captioning from the server

`POST /immich/caption/stream` does the same over HTTP: it captions an album's assets and, with `write_back: true`, writes each caption to the asset's description and its tags to Immich tags.

**Which caption becomes the description.** The `training_prose` variant: one or two sentences at the default
`target_backend` (`sdxl`), more at `flux`. Pass `target_category` for another variant, such as a category name for a
tag list (`identity` is the sidecar endpoints' default). With no prose (a tagger-only backend), the description is
`identity` rather than `training_prose`'s shuffled `training` fallback. The Immich tags are the tagger's raw tags whichever variant
you pick ([ADR 0024](adr/0024-write-prose-as-the-immich-description.md)).

**A person's description is kept.** `write_back_mode` says which assets a write-back may touch:

| Mode | Writes to | Use it for |
|---|---|---|
| `missing` | Assets with no description | A scheduled run: only new assets cost a caption |
| `refresh` (default) | Those, and assets whose description lens wrote | A first run, and re-captioning after a model or prompt change |
| `overwrite` | Every asset | Replacing everything, a person's descriptions included |

Lens tells its own descriptions apart by the Immich tag `argus-lens`, which it attaches with every description it writes (you can also filter on it in Immich). An asset that is left alone comes back as a `skipped` line with the reason, before any captioning, and the final line counts them. If lens can't read an asset's current description, it writes nothing to that asset.

A caption takes a while, so lens reads the description again just before writing (except under `overwrite`). One that appeared meanwhile, or lost its `argus-lens` tag, is kept: the line is `skipped` and still carries the computed caption. A failed second read writes nothing.

Two things to know:

- Descriptions written by lens 0.18 or earlier carry no `argus-lens` tag, so they count as a person's, and lens can't tell the two apart: `overwrite` replaces both. Run once with `overwrite` only over an album where lens wrote every description. Where a person wrote some of them, add the `argus-lens` tag in Immich to the assets lens captioned and run with the default `refresh`, which re-captions the tagged assets and leaves the rest alone.
- If you edit a caption lens wrote, remove the `argus-lens` tag from that asset, or the next write-back replaces your edit (`refresh` is the default); `missing` leaves it alone.

**Captioning new uploads.** Set `library: true` in place of `album_id` to take every image in the library, and `since` to take only those updated after a time. With `write_back_mode: missing` a repeat run captions only what has no description yet, so a scheduled call is enough:

```bash
# e.g. nightly from cron or a systemd timer
curl -sN -X POST "$LENS_URL/immich/caption/stream" \
  -H "Authorization: Bearer $ARGUS_LENS_API_TOKEN" -H "Content-Type: application/json" \
  -d '{"library": true, "write_back": true, "write_back_mode": "missing"}'
```

Lens has no watcher of its own: it is a GPU service that unloads when idle, and the schedule belongs outside it.

Checked against Immich v3.4.2. Immich 3 no longer lists an album's assets in the album answer; lens reads them through the search, limited to the album.

## Without the Immich API

If you'd rather keep Argus Lens decoupled from the Immich API entirely, use `XmpSink` instead: it writes standard `.xmp` sidecars next to your originals, which Immich (as well as Lightroom and digiKam) ingests on library scan. The captioning endpoints expose this directly: pass `write_xmp: true` to `/caption/folder`, `/caption/manifest`, or `/caption/manifest/stream` and each image gets an `<image>.xmp` sidecar with the raw tags as `dc:subject` keywords and the final caption as `dc:description` -- no Immich/Lightroom/digiKam API integration required, just point their library scan at the folder. Existing `.xmp` files are **merged**: lens replaces only those two properties and keeps everything else (ratings, GPS, develop settings, curator face regions); pass `xmp_overwrite: true` to discard the existing sidecar instead. A sidecar that isn't valid XMP is reported as a per-image error and left untouched. The XMP implementation is shared across the suite via [`argus_cortex.xmp`](https://github.com/smk762/argus-cortex).
