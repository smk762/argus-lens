# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `argus-lens eval --judge-saved <scorecard>` scores a saved run's captions with `--judge-model` without captioning
  again, so the judge needn't share a GPU, or a machine, with the captioning model. For this, scorecards now also hold
  each image's sha256, raw prose and raw tags, and the trigger word.

### Fixed

- `workflows/curate_index.py assemble` refuses a `--target` that is not a plain file name, so its captions file can't land outside the run folder.
- Eval JSONL manifests, and the agent-query fixture and report, keep a row whose text holds U+2028 as one line. `str.splitlines()` treated that character as a break and reported the row as invalid JSON.
- `argus-lens eval --clip`: a CLIP failure on one image no longer discards its caption and other metrics. It is recorded as `clip_error` on the image and counted in `clip_errors`.
- The GPU image no longer keeps the lens wheel in a layer: the build mounts `dist/` instead of copying it.
- A model URL on a public 6to4 or Teredo IPv6 address is no longer taken for a self-hosted one.

### Security

- **Breaking:** every request, `GET` and `/health` included, is refused with `403` `untrusted Host` unless its `Host` is
  an IP address, `localhost`, `lens`, `argus-lens` or a name in `ARGUS_LENS_TRUSTED_HOSTS`. A web page that pointed its
  own domain name at lens (DNS rebinding) could list its folders, backends and Immich albums. **Migration:** if a
  browser, proxy, probe or another service reaches lens by any other name (a machine name, also
  the one argus-iris polls, `host.docker.internal`, a generated container name), add that name to `ARGUS_LENS_TRUSTED_HOSTS`.

### Changed

- Caption hashing, source-root confinement and download directory fsync use the matching `argus_cortex` helpers. Upload caption routes share one set of form fields; the OpenAPI shape is unchanged.

## [0.20.1] - 2026-12-27

### Fixed

- A directory run that fails part-way writes the captions it finished before it raises: `.txt` sidecars, or
  `captions.partial.<format>` beside the single-file formats. They were discarded.
- `caption_batch` keeps a result for each image when several share a file name (`x.jpg`, `x.jpg#2`), where the last
  one replaced the others.
- The idle unload checks again under the lock that the model is still idle, so it no longer frees one that was just
  used.
- Immich: a description lens writes always gets the `argus-lens` marker tag first, also when there are no keywords. It
  was left out then, so lens later took its own text for a person's and never replaced it.
- WD14: a missing tags CSV is never downloaded into a model directory you named yourself, even one called after the
  model's repo. After a download, both files' digests are checked again.
- The check on the GPU lock directory reads `chmod` modes in order (`o+w,o-w` is not world-writable) and no longer
  misses `-x,o+w` or `u=,o+w`, which are.

### Security

- `GET /health`, which needs no token, reports `source_root` as the folder's name (`images`), not its absolute path on
  the server. It is still `null` when no root is configured, which is what argus-studio checks.
- `caption --reconcile` sends `ARGUS_LENS_OPENAI_COMPAT_API_KEY` only to a verifier with the scheme, host and port of
  `ARGUS_LENS_OPENAI_COMPAT_BASE_URL` (unset: Ollama on localhost). 0.20.0 sent it to whatever host `--verifier-url`
  named. Any other `--verifier-url` now needs `--verifier-key` or `--verifier-key-file` while that variable is set,
  and the run is refused without one.
  **Advisory: rotate the key if you were affected.** Only 0.20.0 is affected, and only `caption` runs that verified
  with `openai-compat`, had `ARGUS_LENS_OPENAI_COMPAT_API_KEY` set, passed neither `--verifier-key` nor
  `--verifier-key-file`, and gave a non-default `--verifier-url` on another host than the key's own. That host received
  the key as a bearer token, so upgrading is not enough: revoke the key at its provider and issue a new one.

### Changed

- An argus-iris grant that is not an http(s) URL with a host fails the call with `GrantHostUnresolvable`, as one whose
  host does not resolve does ([ADR 0023](docs/adr/0023-fail-a-call-whose-grant-host-does-not-resolve.md)). 0.20.0 ran
  the call unleased at its configured URL, on a GPU iris may be placing other work on. `node:11434` is still read as
  `http://node:11434`.

## [0.20.0] - 2026-12-22

### Added

- `argus-lens caption` reads its keys from files: `--api-key-file`, `--verifier-key-file` and `--refine-key-file`.
  A key passed as a flag shows in the process list and the shell history.

### Changed

- **WD14 runs on the GPU in the images** ([ADR 0025](docs/adr/0025-run-wd14-on-the-gpu-in-the-images-under-a-lease.md)).
  They install the new `local-gpu` extra (`onnxruntime-gpu`), where they ran WD14 on the CPU beside an idle GPU:
  about 12 ms an image instead of 650 ms on an RTX 3090, for about 0.6 GB of VRAM. A `wd14`-only or
  `hybrid:wd14+openai-compat` request now takes a GPU lease, which those took none of before. `[local]` and
  `[wd14]` from PyPI keep the CPU build. A hybrid whose prose stage is a cloud or remote model leases its tag
  stage alone, sized for that stage, and releases it before the prose call.
- CI runs argus-ci v1.4.0 (all four reusable-workflow pins) and its new suite rules; the eval fixture loader and the
  curate-index workflow hash with `argus_cortex.hashing` instead of local copies.
- **Settings are declared and named `ARGUS_LENS_*`** ([argus-cortex#409](https://github.com/smk762/argus-cortex/issues/409)).
  Every lens variable is declared in `argus_lens.declared` and read through `Setting.get()`, so the suite file
  works for all of them, and `.env.example` is generated from the declarations (CI checks it). Renamed:
  `ARGUS_BACKEND`, `ARGUS_ALLOWED_BACKENDS`, `ARGUS_REFINE_*`, `ARGUS_OPENAI_COMPAT_*`, `ARGUS_IDLE_UNLOAD_S`,
  `WD14_*`, `RAM_*` and the `LENS_*` settings now start `ARGUS_LENS_`. **The old names still work** as aliases and
  log a deprecation once; compose files fall back to them on the host too. Vendor keys, `IMMICH_*`, `HF_*`,
  `CORTEX_*` and the shared GPU/admin names are unchanged.
- **Python 3.12 is the floor** (was 3.11), because argus-cortex 0.23 needs it. Images run on 3.13:
  the standalone image is `python:3.13-slim`, and the GPU image stays on
  `nvidia/cuda:12.6.3-runtime-ubuntu24.04` with uv's CPython 3.13 (Ubuntu 24.04's apt Python is 3.12).
  The base image's uid 1000 `ubuntu` user is removed so that `lens` keeps that uid.
- Requires argus-cortex 0.23 (`>=0.23.0,<0.24`; was `>=0.20.0,<0.21`). A set but unrecognised `LENS_READ_ONLY` (`=enabled`) now stops
  the server at start, naming the variable, where it used to leave the server writable. A world-writable GPU lock
  directory (the old `/tmp/argus-gpu`) is refused.
- An Immich original over 50 MiB is now refused, per asset, on pull and on captioning.
  `IMMICH_MAX_ORIGINAL_BYTES` raises the cap.
- An Immich write-back reads the description again just before writing, and attaches the tags before the
  description.
- The Supabase thumbnail stores re-encode an image without its metadata (the orientation is applied to the
  pixels), so the key is the sha256 of the stored bytes, not of the bytes passed in. An image that cannot be
  decoded is refused.
- The dataset export also drops address, postal code, coordinate, ZIP and time zone fields from `exif`.
- `workflows/curate_index.py export` skips a source that resolves outside the source root, a symlink included.
- `caption --output` refuses a directory before the model runs.
- `caption --output` refuses to replace an existing file unless `--overwrite` is passed.
- An empty Replicate output is an error, not an empty caption.
- An argus-iris grant with no scheme (`node:11434`) is read as `http://node:11434`. One that names no usable host is
  handed back, and the call goes unleased to its configured URL.

### Security

- **Leaks an API key; fixed in the next release.** `caption` with no verifier key uses
  `ARGUS_LENS_OPENAI_COMPAT_API_KEY` for the `--reconcile` verifier, where it sent none. The key goes to whatever host
  `--verifier-url` names. If you ran this version with that variable set and a `--verifier-url` on another host than
  the key's own, rotate the key.
- Folder browsing, the Immich pull, `caption_fixture` and `curate_index.py export` refuse a name or symlink that
  leads out of their root or destination folder.
- The Supabase thumbnail stores refuse a decompression bomb and an unsupported content type with a `ValueError`.
- An inline `/v1/chat/completions` image one or two bytes over the size cap is now a `413`.
- The log lines about remote models no longer show part of a password when the URL's userinfo holds an unencoded
  `/`, `?` or `#`, or the user name when the URL has no scheme.
- The standalone `docker run` example passes the API token with `--env-file`, not on the command line.

### Fixed

- An Immich album that reports neither its assets nor a count is an error, not an empty run that reports success.
- A short OCR token no longer confirms a longer name (`pau` does not confirm `Paul`), and a word that is part of a
  longer token is not reported as a near miss.
- A model evicted by another tenant between the residency check and the GPU lease is loaded under a lease that asks
  for its footprint, not one that asks for none.
- Unloading leaves an engine marked loaded while its model is still held, and does not report the VRAM as freed.
- The Postgres exporter writes the empty object or array for a missing JSON column instead of failing the row.
- A failed write of `descriptions.partial.json` no longer destroys the descriptions it already held.
- A malformed, negative or non-finite `ARGUS_LENS_MODEL_IDLE_SECONDS` logs a warning and uses 300 seconds, where a
  malformed one stopped lens from importing.
- A malformed service URL in argus-iris's list no longer breaks the remote-model check, and a failure of that check
  at startup is logged.
- The replay backend reconnects only when the connection was lost, not on any SQL or data error.
- A backend switch that arrives during shutdown is a `503`, not an engine that is never unloaded.
- A closed engine no longer downloads weights.

## [0.19.1] - 2026-12-14

### Changed

- **An Immich write-back describes the photo in sentences** (#287, [ADR 0024](docs/adr/0024-write-prose-as-the-immich-description.md)).
  `POST /immich/caption/stream` defaults `target_category` to `training_prose`, so the description is one or two
  sentences (*"A baby elephant stands in a field at sunset. …"*), not the `identity` tag list it was. Pass
  `target_category: "identity"` for the old caption. The tags are unchanged, and the other endpoints keep
  `identity`. With the default `refresh` mode, the next run replaces descriptions lens wrote with the new wording.
  A backend with no prose (a tagger alone) writes `identity` there, not the randomly shuffled `training` list.

## [0.19.0] - 2026-12-14

### Upgrading

- **`POST /admin/unload` now needs `ARGUS_ADMIN_TOKEN` on every server, loopback-bound ones included.** Unset, it
  answers `503`. A loopback lens used to leave it open to any request without a proxy forwarding header, but nginx's
  default `proxy_pass` adds none, so every caller behind such a proxy could unload the models
  ([ADR 0019](docs/adr/0019-always-require-the-admin-token-for-admin-unload.md)). Set the token wherever iris or
  anything else evicts lens, local development included. `create_app` no longer takes `admin_open_without_token`.
- **`docker-compose.yaml` publishes the port on `127.0.0.1` only.** It was published on every interface, so any
  host on the LAN could call the unauthenticated caption endpoints, which write sidecars into `LENS_SOURCE_PATH`.
  If argus-iris (which evicts through `/admin/unload` on this port), Frigate or a studio on another machine calls
  lens, set `LENS_BIND_ADDRESS` to the host's LAN address, or `0.0.0.0`.
- **The GPU lock directory is `/run/argus-gpu`, `root:argus` mode `2770`, not `/tmp/argus-gpu` `1777`**
  (argus-cortex [#294](https://github.com/smk762/argus-cortex/issues/294),
  [#316](https://github.com/smk762/argus-cortex/pull/316), ADR-0014). The compose default and `.env.example` for
  `ARGUS_GPU_LOCK_DIR` change to `/run/argus-gpu`. In a world-writable directory any local account could plant the
  lock file or hold it and stall every argus GPU job; cortex still accepts one, with a warning. Create it with the
  tmpfiles.d line `d /run/argus-gpu 2770 root argus -` in `/etc/tmpfiles.d/argus-gpu.conf`, then
  `sudo systemd-tmpfiles --create /etc/tmpfiles.d/argus-gpu.conf`. If `.env` sets
  `ARGUS_GPU_LOCK_DIR=/tmp/argus-gpu`, change it to `/run/argus-gpu`. Every GPU service on the host (curator, lens,
  forge, retina) must switch together, or they lock different files and stop excluding each other.
- **A `WD14_MODEL_REPO` that isn't one of the five pinned SmilingWolf v3 repos is refused** unless
  `WD14_MODEL_SHA256` and `WD14_TAGS_SHA256` give the SHA-256 of its `model.onnx` and `selected_tags.csv`. It is
  then fetched from `main` and checked against them, so a push upstream fails the download instead of changing
  the model. It used to be fetched from `main` unverified, with a warning. `docker-compose.yaml` passes both
  variables to the container.
- **`SUPABASE_PUBLISH_ALL=1` alone no longer starts the local Supabase stack on every interface**: set
  `SUPABASE_PUBLISH_ALL_ACK=stock-credentials-on-lan` as well. The target then warns that the secret key and the
  stock postgres login are reachable from every network the host is on.
- **Register each `ollama` service with argus-iris by IP, or by a name lens can resolve.** A grant whose host lens
  cannot resolve now fails the call instead of running unleased (#260, ADR 0023). Docker containers don't use the
  LAN's DNS, so a bare LAN host name registered with iris usually won't resolve inside lens's.

### Security

- **Breaking: every `POST` endpoint needs `ARGUS_LENS_API_TOKEN`, on every bind address** (#238,
  ADR 0020, cortex ADR-0012). The caption, folder, manifest, URL, Immich and `/v1/chat/completions` endpoints take
  `Authorization: Bearer <token>`; a missing or wrong token is a `401`, and with the variable unset they answer
  `503`. `ARGUS_LENS_API_TOKEN` is the suite-wide name (`peers.peer_token_env("lens")`), so one line in the suite
  file reaches lens and every caller that reads it with cortex's `peers.peer_token`; `LENS_API_TOKEN` still works,
  with a deprecation warning, and the suite-wide name wins when both are set. The check is argus-cortex's
  `server.api_token` (one app-wide dependency, `/admin/unload` exempt by route template), not a copy in lens. Every
  deployment must set it, and so must local use: a `serve` bound to `127.0.0.1` earns no exemption, because a
  same-host proxy or tunnel makes every caller arrive from loopback. `GET` endpoints and `/admin/unload` (its own `ARGUS_ADMIN_TOKEN`) are unchanged, and
  `/health` gains `api_token_required`. Callers must send the token: argus-curator, argus-lightbox, the studios and
  Frigate (`api_key` in its `genai` block).
- `create_app` gains `open_without_token` (default `False`): an embedder that serves the app itself is closed
  without the token unless it passes `True`. `argus-lens serve` never does.
- Requires `argus-cortex>=0.20.0,<0.21` (was `>=0.18.1,<0.19`) for `server.api_token`. Cortex 0.19 and 0.20 change
  how the suite file is read (quoting; a root-owned file must be `root:argus` mode `640`) and move the GPU lock to
  `/run/argus-gpu`, which lens's compose already mounts; see argus-cortex's changelog. Cortex 0.20 also stops
  sending a credential over plain `http://` to a host that is neither loopback nor in `ARGUS_PLAIN_HTTP_KEY_HOSTS`:
  the broker and admin tokens to an `http://<ip>:8120` iris, and a remote model's API key. List such a host there
  (the suite file) or use https.
- A remote-model lease (ADR 0017) whose grant names a globally routable Ollama host is handed back and the call goes,
  unleased, to the configured self-hosted URL, with a `remote_lease_grant_not_self_hosted` warning. The self-hosted
  rule was checked on the configured URL only, so a public address registered with argus-iris would have received
  the prompt and image.
- **A remote-model grant whose host does not resolve fails the call** (#260,
  [ADR 0023](docs/adr/0023-fail-a-call-whose-grant-host-does-not-resolve.md)). It was taken for a public address:
  the call ran unleased, while iris believed the GPU free, under a `remote_lease_grant_not_self_hosted` warning. The
  grant is now handed back, `remote_lease_grant_unresolvable` is logged, and `GrantHostUnresolvable` (a
  `ConnectionError`) names the host. A prose caption fails; refine keeps the deterministic captions and starts its
  unavailable cooldown; verify leaves the prose. `/caption/url` answers `503`, not a `400` blaming the image URL. A
  resolver's "try again" (`EAI_AGAIN`) is asked once more before the host counts as unresolvable.

### Added

- **Property-based tests** ([#265](https://github.com/smk762/argus-lens/issues/265)): Hypothesis generates inline
  `/v1` images, chat replies, text claims, paths, and the fragments assembly keeps and removes
  (`tests/test_*_properties.py`). CI runs a fixed set of examples; `HYPOTHESIS_PROFILE=deep` hunts with thousands.
- **Immich: caption the whole library, or what changed since a time.** `/immich/caption/stream` takes
  `library: true` in place of `album_id`, and `since` (ISO 8601). With `write_back_mode: missing` a scheduled
  run captions only new uploads ([docs/immich.md](docs/immich.md)). `ImmichSource` gains `asset_state` and
  `list_library_assets`.
- **The agent-query eval reads argus-lens's own `LENS_GEMINI_API_KEY` and `LENS_ANTHROPIC_API_KEY` first** (#282), so a
  provider's console can tell the eval's spend apart from other suite services'. Unset, it falls back to the shared
  `GEMINI_API_KEY` / `ANTHROPIC_API_KEY` with a warning on stderr. The eval now reads the Argus suite file too, as
  the server does, filling only unset variables.

### Changed

- **Breaking: an Immich write-back no longer replaces a description lens did not write. A hand edit of a caption lens wrote keeps the `argus-lens` tag, so the default `refresh` replaces that edit unless the tag is removed** (#256, ADR 0021).
  `POST /immich/caption/stream` takes `write_back_mode`: `missing` writes only to assets with no
  description, `refresh` (the default) also replaces descriptions lens wrote, and `overwrite` is the old behaviour. Lens marks
  each description it writes with the Immich tag `argus-lens`. An asset left alone is a `skipped` progress line,
  is not captioned, and is counted in the final line's new `skipped` field. **Upgrading:** descriptions written by
  0.18 or earlier carry no tag and count as a person's. `overwrite` replaces a person's descriptions too, so run
  once with it only over an album where lens wrote every description; in a mixed album, add the `argus-lens` tag
  in Immich to the assets lens captioned and run the default `refresh` (see `docs/immich.md`).
  A scheduled run should send `missing` so that it captions only new assets. A lens caption you edited by hand
  keeps its tag, so the default replaces the edit: remove the `argus-lens` tag from that asset to keep it.
- CI calls argus-ci at its `v1.2.0` release (python-ci, suite-rules, suite-check, import-contracts), pinned by commit
  SHA instead of the moving `@v1` tag; Dependabot proposes each later argus-ci release as a PR. The suite-rules
  baseline takes the hits of the rules new to it (`agent-instruction-owners` 2, `cortex-fs-copy` 2, `data-path-join` 6)
  as their to-do list, and drops two `silent-except` hits in `server.py` that are already fixed.

### Fixed

- **`curate_index.py export --variant` checks every row before it writes** (#283). A row lacking the variant used to
  stop the export partway, after earlier rows were already linked into the destination and before the prune ran.
  The error now names the row.
- **`/admin/unload` answers `unloaded: false` for the `replay` backend**, which holds a database connection and no
  model.
- **`/admin/unload` answers `unloaded: false` for a model the idle sweep already freed** (#261). It said `true`
  although the call released no VRAM. A hybrid whose sweep freed one of its two models still answers `true`, as
  unloading frees the other; a hosted-API backend always answers `false`.
- **A path is resolved until it stops changing before it is checked against its root.** The source-root check of
  `/caption/folder`, `/folders` and `/caption/manifest`, the filesystem source and the `.txt` exporter now use
  `argus_cortex.fs.is_within` in place of one `Path.resolve()`. A path that never settles is refused: a `400`
  from the server (it could be a `500`), a `ValueError` from the source and the exporter.
- **Immich 3: an album's assets are found again.** Immich 3 no longer lists `assets` in `GET /api/albums/{id}`, so
  `/immich/caption/stream` and `/immich/pull` saw every album as empty and did nothing, without an error. The
  assets are now read through the metadata search limited to the album; Immich 2 is read as before. A search that
  returns more assets than the album holds is refused (a `502`), because Immich ignores a filter it doesn't know
  and would answer with the whole library.
- **Refine: a monochrome rewrite that copies a run of colours from its inputs is no longer rejected.** A tag or
  prose phrase such as "red black beard" or "grey white hair" now grounds each colour with the noun after the run,
  the way the rewrite is read.
- **`curate_index.py export` stays inside the destination.** A row whose `name` or `shoot_id` is not a single path
  part (absolute, with a separator, or `..`) is skipped and counted, and such a `--name` is refused. Before, the
  export could write captions and links outside the destination, and the prune could delete files there.
- **WD14: a cached model whose `selected_tags.csv` is missing gets the CSV downloaded**, in the default cache or a
  per-repo subdir, instead of failing on every load. In a caller's flat model dir, which is never written to, the
  error now names the missing file when the model is resolved.
- **Dataset export: `read_results()` reads captions and variants in one `REPEATABLE READ` transaction**, so a
  concurrent write cannot pair a caption with another revision's variants.
- **Dataset export: a re-export no longer clears `asset.thumbnail_key`.** A write whose asset row has no
  `thumbnail_key` keeps the stored one, on the plain-Postgres path and in `lens.write_captions`; a new key still
  replaces it.
- **Dataset export: moving a caption to a new key moves its variants, fragments and embeddings.** Their foreign keys
  now cascade on update, so the key move the change feed records no longer fails on a caption that has children.
  `ensure_schema()` and the Supabase migration upgrade the foreign keys of an existing database once.
- **Supabase migration: `lens.write_captions` and `lens.match_captions` are revoked from `anon` and `authenticated`
  by name**, not only from `PUBLIC`, so a default privilege cannot leave them callable with the publishable key.
- The plain-Postgres upsert names the schema's columns, not a row's keys; a key outside the schema is not written,
  as on the Supabase path.
- A remote-model call that runs unleased because argus-iris can't be reached logs `remote_call_unleased` each time,
  so those calls can be counted; they used to run silently.
- The DNS cache behind the self-hosted check is read and changed under a lock: two threads leasing at once could
  raise `RuntimeError: dictionary changed size during iteration` while a full cache was evicting, and fail the call.
- `/v1/chat/completions` gives each completion a random id (`argus-cmpl-<uuid4 hex>`); it was the Unix second, so
  two completions in the same second shared one.
- A text claim is no longer confirmed by a word inside a longer, unrelated OCR token ("Paul" in "PAULSON"): a word
  read across tokens must start and end on token boundaries, as OCR's split pieces ("BECQ UEREL") do. Such a
  word is no near miss either, so a name OCR ran into its neighbour ("Kodak" in "KODAKFILM") is left
  unverified and its sentence is kept, not dropped as contradicted.
- `workflows/curate_index.py` reads the whole word after a number when checking for a magnitude ("3 dozen"), so a
  wide gap before it, or a longer word starting with one ("hundredweight"), no longer changes the count.
- `make test-supabase`, `make eval-agent-load` and `make eval-agent-check` stop with a clear error when
  `supabase status` fails or reports a connection variable empty, instead of running against empty values.
- A model the registry's idle sweep (`ARGUS_MODEL_IDLE_SECONDS`) freed is no longer reported resident: `/health`
  says `unloaded`, `gpu.loaded` is false and `gpu.resident` drops it, and the next caption reloads it as a cold
  start, leasing its full footprint instead of asking the coordinator for no room. A caption that arrives
  while that reload runs waits for it and then leases as resident.
- The `/v1` (Frigate) router's engines count like the rest: `/health` lists them in `gpu.resident` (as
  `v1:<model>`) and reports them busy, `/admin/unload` frees them and answers 409 while a `/v1` caption runs.
- Stopping the server drains running captions, unloads every engine (`/v1` ones included) and closes the lineage
  recorder's connection pool once, after them.
- `workflows/curate_index.py export` skips a row whose source image is missing (no dangling link, no orphan
  caption; an earlier export's pair for it is pruned) or whose `rel_path` is absolute or climbs out with `..`, and
  says how many it skipped.
- A text claim with no name in it (empty, or titles only) is no longer reported as confirmed by the transcript.
- Rewriting a caption with a different `final_caption` under the same asset and version deletes its embeddings
  (a new trigger, `lens.drop_stale_embeddings`), so `match_captions` no longer ranks it by its old text; the change
  feed's `write` row is the cue to embed it again. The same text written again keeps them. Existing databases get
  the trigger from `ensure_vector_schema()` or by applying the Supabase migration again.
- WD14 model files already in the cache are checked against their pin once per process, as a fresh download is. A
  truncated, corrupted or replaced model or tag CSV now fails with `DigestMismatch` naming the file, instead of
  being served from the cache indefinitely.
- A model download with no pinned digest that ends short of its `Content-Length`, or is empty, is refused
  (`IncompleteDownload`) and never renamed into place, where it would have been cached as complete.
- `/v1` answers a `data:image/*;base64` URI with no payload (no comma, or nothing after it) with a 400
  `invalid_image`, not a 422 "no image found".
- A failed read of iris's `GET /services` keeps the last good list and retries after 15 s, instead of clearing it
  for five minutes: a transient error no longer sends calls to iris-managed Ollamas unleased.
- `workflows/curate_index.py` reads headcount words up to ninety-nine ("Seven people, two of them children" is 7,
  not 2), and a count it can't read ("a hundred people", "dozens") is unknown rather than the next number.
- `eval/agent_query/load_fixture.py` downloads only `https` originals.
- CI pins `actions/checkout` and `astral-sh/setup-uv` to commit SHAs.
- The release workflow pins every action to a commit SHA too.
- The agent-query eval resumes from a `runs.jsonl` whose last record was cut inside a multi-byte character: the
  torn line is dropped like any other cut-off record instead of stopping the resume with `UnicodeDecodeError`.
- A remote model host's DNS answer is cached for five minutes, not for the life of the process, so a re-addressed
  GPU box is classified (self-hosted or not) by its new address; a full cache makes room instead of never caching
  a new host.
- A slow or stalled iris `GET /services` read no longer holds up every caption: one thread refreshes while the
  others use the last snapshot.
- The affiliation check reads a hyphenated "blue-gray uniform" as both colours (ambiguous), not as gray alone, so it
  no longer drops "Union" from such a caption.
- uv resolves no release younger than seven days (`exclude-newer`), with `argus-cortex` exempt.
- `/v1/chat/completions` answers a data URI whose base64 holds a non-ASCII character with `400 invalid_image`,
  not a 500.
- The curate workflow's headcount reads "3 dozen" or "2 hundred people" as no count it can read (null), like
  "three dozen", instead of 3 or 2. A symlink `export` over an earlier `--copy` export replaces the copy with the
  link, so a source changed since the copy is what gets trained on.
- On a monochrome image, the refiner checks every hue in a run of them ("red black beard" checks red beard too),
  so an invented colour placed before a grounded one is rejected.
- The WD14 digest cache also keys on inode and ctime, so a verified file replaced with same-size bytes and its
  mtime put back is hashed again; the key comes from the hashed handle, and a file changed mid-hash isn't cached.
- The agent-query eval's resume stops on a bad last record that ends in a newline (it was written whole, so it
  is corruption), instead of dropping it as a cut-off write.
- Dependabot waits seven days after a release before proposing it.
- The docs list only `host:port` in the `LENS_URL_ALLOWED_HOSTS` example, and document `ARGUS_GPU_LOCK_DIR`
  (compose only: the host directory mounted for the GPU lock; its mode is advised, not checked).
- The Supabase stack tests delete only the assets they wrote, never the rest of the stack's `lens.asset`.
- `uv.lock` is relocked to current releases. `filelock` 4.3.3 (pulled in by the `torch`/`local` extras) clears the
  open Dependabot advisories against 4.2.x. No requirement in `pyproject.toml` changed: argus-cortex 0.20.0 and
  argus-ci v1.0.0 were already the latest.

## [0.18.0] - 2026-12-05

### Upgrading

- **The Docker images run as an unprivileged user (`lens`, uid/gid 1000, `HOME=/home/lens`), not root.** In
  `docker-compose.yaml` the model caches are now mounted at `/home/lens/.cache/{huggingface,wd14_tagger,ram_plus}`
  and `HOME` is set, so a compose file of your own that mounts them at `/root/.cache/...` needs the same change
  (set `HOME=/home/lens` and the new targets; that layout also works with older, root images). Before the first
  `up`, give uid 1000 back what the root container wrote:
  `sudo chown -R 1000:1000 ~/.cache/wd14_tagger ~/.cache/huggingface ~/.cache/ram_plus`, plus any root-owned
  `.txt`/`.xmp` sidecars under `LENS_SOURCE_PATH` that you caption again with `overwrite`. The GPU lock directory
  must be writable by uid 1000. Do not use a world-writable `/tmp` directory for it: any local account could plant
  the lock or hold it and stall every GPU job. Create `/run/argus-gpu`, `root:argus` mode `2770`, with the
  tmpfiles.d line `d /run/argus-gpu 2770 root argus -` in `/etc/tmpfiles.d/argus-gpu.conf`, then
  `sudo systemd-tmpfiles --create /etc/tmpfiles.d/argus-gpu.conf`.
  For another uid, set compose's `user:` and make those paths writable by it. The suite settings file
  `/etc/argus/suite.env` stays owned by root, group `argus` (gid 8120), mode 640: the container joins group 8120
  (`group_add`), which is how uid 1000 reads it. The 0.16.0 note that it must be root-owned because the image ran
  as root no longer applies.

### Added

- **Remote models lease from argus-iris (#200, ADR 0017).** With the broker configured, each call the `openai-compat`
  prose backend, the refiner and the `openai_compat` verifier make to an Ollama iris serves leases `ollama:<model>`
  (new kinds `prose`, `refine`, `verify` in `gpu-tenant.yaml`) at the caption's priority, and goes to the Ollama
  the grant names. Cloud URLs, an Ollama iris doesn't serve, no broker, or an unreachable one: unleased, as before.
  A hybrid whose prose stage is remote now leases its tag stage alone and the prose call separately, so the GPU is
  free between the two stages.
- **A warning for a self-hosted remote model iris doesn't serve (#200).** With `ARGUS_GPU_BROKER_URL` set, `serve`
  (at startup, off the event loop) and `caption` compare the prose, refine and verifier URLs with iris's `ollama`
  services (`GET /services`) and log `remote_model_not_iris_managed` for a self-hosted one (a host that is not
  globally routable) that none serves: its calls stay unleased, so iris can't queue them or see an Ollama with no
  GPU. A public (cloud) URL is never flagged, and the check never fails or blocks startup.

### Changed

- **`argus-lens caption <directory> --output FILE` is a usage error.** `--output` names the file for a single
  image; with a directory it was silently ignored while the command reported success. Use `--format`, which
  writes into the directory.
- **`/admin/unload` is closed without `ARGUS_ADMIN_TOKEN` unless the server is bound to loopback** (ADR 0016). It
  was open whenever the token was unset, and the Docker images bind `0.0.0.0`, so an unconfigured deployment let
  anyone on the network unload every model. It now answers `503` there; `argus-lens serve` on its `127.0.0.1`
  default still needs no token. Set `ARGUS_ADMIN_TOKEN` in the host's `.env` wherever argus-iris evicts lens.
- **`GET /folders` no longer returns absolute server paths.** The `root` and `abs_path` fields, and each folder's
  `abs_path`, are gone; `path`, `parent` and each folder's `rel_path` (relative to the source root) are what a
  client navigates by. They disclosed the host's directory layout to anyone who could reach the port.

### Fixed

- **`/health` reports `model_state: "cpu"` for a model that `device="auto"` loaded on the CPU**, not `"gpu"`, so a
  broker isn't told GPU memory is held. The device is resolved once at load, never by `/health` itself.
- Hedge removal keeps the verb plural after irregular plurals: "two women may be dancing" becomes "two women are
  dancing", not "... is dancing".
- **The published GHCR image can record lineage (#199).** `Dockerfile.standalone`, which `release.yml` pushes,
  installed only `[server,local]`, so `LENS_RECORD_LINEAGE=1` failed with `StoreError` and the `openai`/`replicate`
  backends were missing. It now installs the same extras as `Dockerfile` (`server,local,openai,replicate,lineage`),
  and `test_compose` keeps the two in step.
- `/v1/chat/completions` refuses `HTTP://` and space-padded remote image URLs with the documented 400. It also
  refuses a `data:` URI that isn't `image/*;base64`, or any other scheme, as `invalid_image`. Before, an uppercase
  scheme fell through as "no image found" (422), and a non-image `data:` URI was handed to the image decoder.
- `workflows/curate_index.py` reads a thousands-separated headcount whole ("1,000 people" was 1), and returns no
  count for a decimal or a range ("2-3 people" was 2). Its JSONL reader skips a line that is valid JSON but not
  an object (`null`, `3`, a list) with a warning, as it skips a torn line, instead of handing it to a caller.
- Freeing a model no longer raises when `import torch` itself fails with an `OSError` or `RuntimeError` (a
  missing or mismatched CUDA library). The CUDA cache release logs it and skips, as it does without torch.
- The Supabase change subscriber (`CaptionChangeSubscriber`) rides out a 5xx or 429 from the gateway, or
  PostgREST's "database unreachable" codes, as it rides out a dropped connection. Those arrive as
  `postgrest.APIError`, not transport errors, so they ended the stream during the same outages that drop the
  socket. Auth and schema errors still end it.
- The caption change feed announces an `UPDATE` that changes a caption's key (`asset_sha256`, `version`) as a
  `delete` of the old key followed by a `write` of the new one. It logged only the write, so a subscriber
  replaying the feed kept a stale caption under the old key. `ensure_schema()` replaces the trigger function. On
  a Supabase project that already applied the migration, re-run the `record_caption_change` function from
  `supabase/migrations/20261129000000_lens_dataset.sql` (it is `CREATE OR REPLACE`).
- `/immich/pull` and `/immich/caption/stream` close their Immich connection pools when the response ends, even if
  the client disconnects before the first line. The pools were closed only in the NDJSON generator's `finally`,
  which never runs if the body never starts, so repeated early disconnects leaked connections.
- WD14 model files are downloaded from a pinned commit of each of the five bundled repos, not `main`, and each file
  is checked against its SHA-256 before it is renamed into place. An upstream push or a tampered repo now fails
  the download instead of silently changing the model or its tags. A `WD14_MODEL_REPO` that isn't one of the five
  is still fetched from `main`, unverified, with a `wd14.unpinned_repo` warning. Files already in the cache are
  used as they are.
- The Molmo and Florence verifiers download their weights before their first GPU lease, not inside it, so a
  cold first reconcile no longer holds the lease through a multi-gigabyte download (#191).

## [0.17.0] - 2026-12-02

### Added
- **`metadata.backends` records which models made a caption** (#188): `{tag, tag_model, prose, prose_model,
  prompt_preset}` on every live caption, and so in the lineage store. A hybrid names both stages, and a prose-only
  backend or a tagger alone leaves the other side `null`. Model ids come from the backend (`qwen3-vl:8b-instruct`, the
  Florence-2/BLIP-2 checkpoint, the WD14 or RAM++ repo), and `prompt_preset` is the openai-compat preset name, or `"custom"`.
  Base URLs, keys and custom prompt text are never recorded. For argus-lightbox's "Captioned by" line.

### Changed
- **OCR text reads send `X-Argus-Priority`** (#185): the OCR verifier passes lens's class for the caption in hand
  (`interactive` for one image, `batch` for a multi-image job) to `OcrClient.read(priority=)`, as the pose check
  already does. argus-retina's OCR server doesn't rank by it yet. Requires `argus-cortex>=0.18.1`.
- **The `openai-compat` reconcile verifier asks once** (#184): a VQA host it can't connect to no longer costs three
  connect timeouts per dispute mid-caption; the failure is a counted reconcile error and the prose stands.
  `VisionChat.ask` takes `attempts=`; the offline faithfulness judge keeps three tries.

### Fixed
- **A posture word about something other than a person is no posture claim** (#182): "A dog sitting next to a
  woman" no longer has its correct "sitting" judged against puppet's measured woman and dropped. A claim needs every
  use of the word to have a person (or a pronoun) as its subject; a use lens can't place stays unchecked.
- **Reconciling runs after the caption's GPU lease is released** (#183): the pose check, OCR and VQA calls no longer
  run while lens holds the GPU, so a sibling sharing it (argus-puppet, a local VQA model) can lease and answer
  instead of failing every check after its retries. A verifier that runs a model on lens's GPU (`molmo`, `florence`
  on CUDA) leases around each model call, with the caption's lease kind. Every caption that reconciles holds the
  lease for less time.

## [0.16.0] - 2026-12-01

### Added
- **The dataset schema documents itself** (#161). Every table and column of the `lens` schema now carries a `COMMENT ON`, created by both write paths and by the Supabase migration, so a person or an agent querying the dataset can read what each holds. On Supabase the MCP server's read-only role (`supabase_read_only_user`) may now call `lens.match_captions`. The agent-query eval takes its comments from the schema (`exporters.dataset.COMMENT_STATEMENTS`), removes them for its plain MCP arm and restores them afterwards. A local stack needs `make supabase-reset` to pick up the changed migration.
- **Postgres dataset exporter** (#161, first part). `exporters.postgres.PostgresDatasetExporter` writes captions to a
  `lens` schema as a queryable dataset: `asset`, `caption`, one `caption_variant` row per variant and one
  `caption_fragment` row per bucketed fragment, with backend, lens version, refine model and headcount as columns.
  EXIF is stored with location fields dropped. Writes are one transaction per caption and idempotent per asset and
  caption version, and a re-read rebuilds each `CaptionResult` exactly. The rows are built by the dependency-free
  `exporters.dataset`, so later write paths share one schema. New `postgres` extra (psycopg); the file exporters
  are unchanged. See [docs/dataset-export.md](docs/dataset-export.md).
- **Supabase dataset exporter** (#161). `exporters.supabase` writes the same rows through `supabase-py`, with
  `SupabaseDatasetExporter` for the sync client and `AsyncSupabaseDatasetExporter` for the async one. A write is
  one `rpc()` call to `lens.write_captions`, so a batch of captions is written in one transaction and one round
  trip; a write that fails in transport is sent again and changes nothing when the server had already applied it.
  Reads are paged. `migration_sql()` generates the project migration (tables, function, grants), and a local stack
  (`make supabase-start`, `make test-supabase`) runs the tests. New `supabase` extra.
- **Thumbnails in Supabase Storage** (#161). `exporters.supabase_storage` stores a thumbnail in a private bucket
  under the sha256 of its bytes (`SupabaseThumbnailStore`, `AsyncSupabaseThumbnailStore`), and the asset row's
  `thumbnail_key` names it. Uploads are safe to repeat and never overwrite.
- **Caption change feed and Realtime subscriber** (#161). A trigger appends one row to `lens.caption_change` per
  caption write or delete, with a `seq` in commit order. `exporters.supabase_realtime.CaptionChangeSubscriber`
  yields each change exactly once, in order, across a dropped connection; `PostgresDatasetExporter.read_changes`
  reads the same feed without Supabase. Caption writes are now serialised to keep the order.
- **Caption embeddings in pgvector** (#161). Both dataset exporters gain `write_embeddings`, `read_embeddings` and
  `nearest` (exact cosine search through `lens.match_captions`), on a `lens.caption_embedding` table keyed by
  caption and model. lens stores vectors it is handed; it does not compute them.
- **Agent-query eval** (#161, second part), in [eval/agent_query](eval/agent_query/README.md). One model answers 40
  questions about a captioned dataset in three arms: SQL written from the schema alone, the local Supabase stack's
  read-only MCP server, and the same server with docs written for agents (`COMMENT ON` plus a skill file). The
  fixture is 200 CC0 photos and 240 lens captions. Each task's reference SQL is checked against a ground truth
  computed from the fixture files before any model runs. The harness prints a price first, enforces a hard spending
  cap, can resume, and reports success per arm against the run-to-run noise floor with a failure taxonomy. It works
  with Claude, Gemini, or a local Ollama model. `make supabase-start-mcp`, `make eval-agent-load` and
  `make eval-agent-check` set it up. Results for four models and the method are in the
  [write-up](docs/supabase-writeup.md), with part 1 (the exporter) first.
- **Zero-config argus-iris registration** (argus-cortex 0.15). `argus-lens serve` registers `gpu-tenant.yaml` with
  the GPU broker at startup (a FastAPI lifespan around `argus_cortex.gpu.aregistered`, reusing the default engine's
  coordinator), re-registers every five minutes, and sends `DELETE /tenants/argus-lens` on shutdown, so iris knows
  the `lens-captioner` resident before the first caption and gets `ARGUS_ADMIN_TOKEN` for `/admin/unload` from the
  registration. It never blocks startup and does nothing without `ARGUS_GPU_BROKER_URL`.
- **`/health` is the suite's `ServiceHealth`** (argus-cortex#212), served by `argus_cortex.service.install_health`.
  Every field it had is still there with the same name and meaning (`status`, `service`, `version`, `backend`,
  `allowed_backends`, `source_root`, `read_only`, `immich`, `immich_write_back`, `gpu`, and the resident contract's
  top-level `model_state`, `busy`, `idle_s`). New beside them: `service_version`, `started_at`, `wire` (empty: lens has
  no versioned wire constant), `capabilities` (a map: `caption`, `immich`, `immich_write_back`), `checks` (empty),
  `build` (`ARGUS_BUILD`) and `peer` (`ARGUS_PEER`). It still always answers `200`: there is no readiness gate, since
  the model loads lazily and argus-iris treats a non-200 from a resident as a failure.
- **Suite-wide names for reconcile's sibling services** (argus-cortex#209). The OCR server is `LENS_OCR_URL`, then
  `ARGUS_OCR_URL`; argus-puppet is `LENS_POSE_URL`, then `ARGUS_PUPPET_URL`. Each is read from the environment and
  then the suite settings file (`~/.config/argus/suite.env`), through `argus_cortex.peers`.
- **Suite settings file.** `argus-lens serve` calls `argus_cortex.settings.apply()` at startup, so shared values kept
  in the suite file (`HF_TOKEN`, `CORTEX_PG_URL`, a cloud key) reach the code that reads the environment; a variable
  already set is never replaced. `compose.suite.yaml` is an opt-in override that mounts the file read-only at
  `/etc/argus/suite.env` (`COMPOSE_FILE=docker-compose.yaml:compose.suite.yaml`). The lens image runs as root, so the
  mounted file must be root-owned today (argus-cortex#218). (Superseded in 0.18.0: the image runs as uid 1000 and
  reads the file through group `argus`, gid 8120.)
- `docker-compose.yaml` labels the container for argus-iris's service directory (`argus.peer: lens`,
  `argus.service: argus-lens`, `argus.health: /health`, `argus.port: "8080"`) and sets `ARGUS_PEER=lens`.

### Changed
- **Compose mounts the suite settings directory** (#178, argus-cortex ADR-0009). `docker-compose.yaml` mounts `/etc/argus` read-only and adds group `8120`, so the container reads `/etc/argus/suite.env` (owned by root, group `argus`, mode 640; `python -m argus_cortex.settings --container` prints the host steps). A host without the directory still starts. `compose.suite.yaml`, which mounted `~/.config/argus/suite.env` and needed a root-owned copy, is no longer needed: it now repeats the directory mount, so a `COMPOSE_FILE` that names it keeps working. The compose file and `.env.example` no longer set `ARGUS_GPU_COORDINATOR` or `ARGUS_GPU_BROKER_FALLBACK`: the broker URL selects the broker and the lease is its default fallback. To run the lease without a broker under Docker, set `ARGUS_GPU_COORDINATOR=lease` in the suite file; a value in `.env` no longer reaches the container.
- **`.env.example` no longer sets `WD14_MODEL_DIR` or `HF_HOME` to a developer's home directory**: both lines are commented out, showing the default each falls back to when unset.
- **`hf-inference` goes through cortex's `RemoteBackend` too** (#172). It posts the JPEG as the request body with `RemoteBackend.post_bytes`, so every lens model call except the official-SDK `openai` backend now shares cortex's retries and errors. A failed call raises `argus_cortex.backends.BackendError` instead of an `httpx` error, and a connection that could not be made is tried up to three times. Needs `argus-cortex>=0.18.0` (every extra's pin moves from `>=0.16.1,<0.17` to `>=0.18.0,<0.19`).
- **The remaining JSON model calls go through cortex's `RemoteBackend`** (#172). The `openai-compat` and `nvidia-nim` caption backends, the caption refiner's rewriter and the RAM++ description writer each hold an `argus_cortex.backends.RemoteBackend` instead of building an `httpx` client. A failed call raises `argus_cortex.backends.BackendError` (the `httpx` error is its `__cause__`) instead of an `httpx` error. The caption backends and the description writer try a connection that could not be made up to three times; the rewriter still sends once and fails fast, because the refiner has its own retry loop and outage cooldown, and `metadata["refine"]["error"]` still names the underlying error (`ConnectError: ...`). The `openai` backend, which uses the official SDK, keeps its own client.
- **The eval judge and the OpenAI-compatible reconcile verifier call through cortex's `RemoteBackend`** (#172). Both used one `httpx.post` helper (`chat_completion`); it is replaced by `reconcile.verifiers.openai_compat.VisionChat`, an `argus_cortex.backends.RemoteBackend`. A failed call now raises `argus_cortex.backends.BackendError` instead of an `httpx` error, a connection that could not be made is tried up to three times, and a request the server may have received is never sent twice. Each judge or verifier keeps one HTTP client instead of opening one per question.
- **Lens's backend base classes subclass cortex's** (#172). `CaptionBackend` is now an `argus_cortex.backends.Backend` and `LocalBackend` an `argus_cortex.backends.LocalBackend`, so the suite has one backend contract and one `LocalBackend` family. Behaviour is unchanged: the device is still resolved late and never to `mps`, and `kind` keeps lens's `local` / `cloud` values. A local backend gains the `device` attribute cortex's contract names, resolved on each read.
- **README rewritten as an overview** with a worked example (one CC0 photo, the models' output and the captions built from it). The reference sections moved, unchanged, to `docs/`: `install`, `usage`, `backends`, `reconciliation`, `refinement`, `evaluation`, `server`, `immich`, `gpu-sharing`, `replay` and `docker`. Links to the old README anchors (`#immich`, `#reconciliation-...`) now land on the overview.
- **argus-cortex `>=0.16.1,<0.17`** (was `>=0.15,<0.16` on `dev`, `>=0.11,<0.12` in 0.15.0). Behaviour that changes
  with it:
  - **A suite-wide OCR or puppet URL now turns that reconcile check on.** With `LENS_OCR_URL` or `LENS_POSE_URL`
    unset or blank, a `--reconcile` run uses `ARGUS_OCR_URL` / `ARGUS_PUPPET_URL` when one is set (environment or
    suite file), where it used to run without that check. Set lens's variable to `off` to opt out. Blank no longer
    means "off" when the suite-wide name is set.
  - **A malformed OCR or puppet URL is an error** (`PeerRefused`, a `ValueError` naming the variable and never the
    value) as soon as the verifier is built, including a malformed suite-wide URL when lens's own is unset. A
    trailing slash is dropped.
  - **cortex reads the suite file for its own variables**: `LENS_READ_ONLY` (through `env_flag`),
    `ARGUS_ADMIN_TOKEN`, the `ARGUS_GPU_*` variables and `CORTEX_*` are found in `~/.config/argus/suite.env` or
    `/etc/argus/suite.env` when the environment does not set them. With no suite file nothing changes.
  - **`/health` is no longer in `/openapi.json`**, sends `Cache-Control: no-store`, and its key order changed.
  - `.env.example` drops `ARGUS_GPU_BROKER_FALLBACK` (still read, default `lease` in `docker-compose.yaml`).
- **argus-cortex 0.15** (from `>=0.11,<0.12`). `ARGUS_GPU_BROKER_URL` and `ARGUS_GPU_BROKER_TOKEN` are now
  all the broker needs: the URL alone selects it and the manifest is found at `/app/gpu-tenant.yaml`.
  `docker-compose.yaml` no longer defaults `ARGUS_GPU_COORDINATOR` to `none` (which would have overridden that) and
  drops `ARGUS_GPU_TENANT_MANIFEST` / `ARGUS_GPU_TENANT`; `.env.example` drops them too. Set
  `ARGUS_GPU_COORDINATOR=none` to ignore a broker URL.
- `gpu-tenant.yaml`: the `lens-captioner` resident drops `base_url: http://morpheus:8100`. The broker places it on
  the node whose agent reports the `argus-lens` container, at that node's host and the container's published port.

- **`pose` verifier: posture words checked against argus-puppet's measured pose** (argus-puppet#1). With
  `LENS_POSE_URL` set (and optionally `LENS_POSE_TIMEOUT_S`), reconcile sends posture to argus-puppet's
  `POST /pose` ahead of the `--reconcile` verifier and reads the primary person's `labels.stance` (wire 1.1).
  A `pose` dispute is corrected only when the tags and the measurement agree; a new `posture` claim (the
  prose's one posture word, no posture tag) the measurement contradicts is dropped from the prose. Pose words
  are never added. It abstains on several people, an `unknown` stance, a word puppet can't judge (`kneeling`,
  `squatting`) and a 1.0 server. A failed read is a counted error and never rewrites or drops a word. The
  call goes through `argus_cortex.net.fetch` to the configured host only, without redirects, retrying a 503
  twice per `Retry-After`, with `X-Argus-Priority` following lens's own lease kind. `--reconcile pose`
  checks posture alone.

### Fixed
- **Dropping a contradicted posture word keeps an "and" that joins two noun phrases.** "A man standing and a dog barking nearby" became "a man a dog barking nearby"; it is now "A man and a dog barking nearby". "standing and smiling" still becomes "smiling".
- **A glob with an unclosed brace finds images again.** `*.{png,jpg` matched nothing after brace groups arrived; the brace is dropped and its commas split, as before (`*.png` and `jpg`).
- **Location fields inside a list are dropped from exported EXIF.** `drop_location` recursed into mappings only, so a GPS key in a list of regions reached the dataset. It now recurses through lists and tuples.
- **An empty `errors.jsonl` no longer warns of a torn line** when `workflows/curate_index.py caption` resumes.
- **The dataset exporter's docs say PostgreSQL 14+**, not 13+: the change feed uses `CREATE OR REPLACE TRIGGER`.
- **The agent-query fixture loader can fetch every photo** (#161). 86 of the 200 fixture photos were downscaled by quarry before captioning, so their `sha256` matches no public URL and a load without local images stopped at the first one. `photos.json` now records `source_sha256`, the hash of the public original, and the loader checks a download against that.
- **The Postgres dataset exporter lost writes made after a read.** `read_rows` left psycopg's implicit transaction
  open, so a later `write()` on the same connection was a savepoint that was never committed.
- **Replay lookups count as in flight.** `unload()` (and `POST /admin/unload`) refuses, and `close()` waits, while a
  replay lookup runs, as they already did for live inference; before, the replay backend could be unloaded under a
  running lookup, and a lookup starting during `close()` was not refused.
- **`/immich/caption/stream` closes its Immich clients on any album-listing error**, not only on an HTTP error, like
  `/immich/pull` does.
- **`workflows/curate_index.py caption` trims a torn last row before building the resume set.** A last row that was
  whole JSON but lost its newline counted as done and was then cut off, so its image was never captioned.
- **Prose training captions kept losing poses and props.** Identity suppression let any four words sit
  between "with" and an identity noun, so "with her hands in her hair" and "with a hat over her eyes" were
  cut whole. Only modifiers may sit there now; "with a cane and a grey beard" loses the beard alone.
- **Tags-only runs dropped `girl`/`boy` beside `woman`/`man`.** With no prose there is no evidence either
  way, so both nouns are kept, as the other reconciliation rules already did.
- **`caption_directory(glob=...)` with a directory in the pattern.** `raw/*.jpg` was rewritten to
  `*.raw/*.jpg` and matched nothing; it is now globbed as written. A pattern that is absolute or contains
  `..` raises `ValueError`, and a match that resolves outside the directory is left out.
- **Cold-start bursts waited on the engine's own weights.** Concurrent first requests each asked the GPU
  coordinator for the full footprint. The load is now single-flight: later requests wait for it, then lease
  as resident.
- **OOM retry could not free the memory that ran out.** Cleanup and backoff ran while the OOM's traceback
  still held the failed frames. They now run after it is dropped; `OOMDeadlineExceededError.last_error`
  carries no traceback.
- **Molmo verifier loaded in float32** (about 30GB). It now loads in the checkpoint's dtype.
- **Faithfulness judged a trigger word with underscores** (`sks_person`) as a claim.
- **Text claims ran into the next sentence** after a two-letter surname or a suffix ("Henri Xu. The").

## [0.15.0] - 2026-11-21

### Added
- **`ocr` text reader for reconcile (#141).** `text` claims (names and quotes the prose says it read) can be
  checked by argus-retina's OCR server (`ghcr.io/smk762/argus-retina-ocr`, PP-OCRv6 small, CPU) through
  cortex's `OcrClient`. With `--ocr-url` / `LENS_OCR_URL` set, text claims go to OCR and everything else to
  the `--reconcile` verifier; `--text-verifier` / `LENS_TEXT_VERIFIER` picks another reader (`ocr`,
  `florence`, `openai-compat`, `molmo`). A failed reader falls back to the `--reconcile` verifier when it
  can read, `ReconcileChange.source` names the reader that decided, and with no reader left the failure is
  counted, never skipped. `--reconcile ocr` checks text claims alone.
- **`argus-lens eval --judge-model`: claim-level faithfulness.** A vision model behind any
  OpenAI-compatible endpoint rates each caption claim 0–100 against the image, following the
  HalDec-Bench protocol. The scorecard reports the unsupported-claim rate of the final caption
  (gated by `--fail-on-regression`) and of the raw backend output, plus their paired difference,
  which shows whether assembly removes hallucinations or adds them. New flags: `--judge-url`,
  `--judge-key` (or `ARGUS_JUDGE_API_KEY`), `--judge-threshold`. See `eval/README.md`.
- **`/health` and `/admin/unload` follow argus-cortex's resident contract (#144),** which argus-iris
  reads. `/health` carries `model_state` (`unloaded`, `cpu` or `gpu`), `busy` and `idle_s` at the top
  level, beside the `gpu` block, so iris no longer logs lens as off-contract and can see a caption running.
  `/admin/unload` answers `model_state` and `unloaded`, or `409 {"status": "busy", "active": n}` while a
  caption runs, unloading nothing (before: `unloaded: false`).

### Changed
- **A text claim is dropped only when the transcription contradicts it (#141).** Before, any claim the
  transcription didn't contain lost its sentence. Transcriptions are rarely complete: on the lightbox tape
  images, retina OCR missed curved, vertical and small scene text, and that rule dropped 14 of 25 true claims
  (CINE RADIO, THE WINDMILL, Coca-Cola, ...). Now a claim goes when part of it was read and part not, or a
  long word is a near miss ("72801-H" for "72804 H"); a claim nothing of which was read is kept. On the tape
  that drops 0 true claims and 3 of 6 false ones, and the #87 Nobel diploma case is still dropped. Matching
  also tolerates words run together ("N.Y.PUBLIC") and dropped accents ("Cafe" for "Café").
- Requires argus-cortex 0.11 (for `OcrClient`).
- **Hint words:** "leaning" and "leans" are pose only (they were pose and action, so a fragment's category
  came from tie-breaking), and "looking at camera" is pose beside "looking at viewer", not identity, which
  training captions drop.
- A clause with no content words ("It is") is dropped whether or not the tagger returned tags; before, it
  survived only without tags.

### Fixed
- `ArgusLens.close()` waits for running captions before unloading, and no lineage write reaches a closed
  recorder: a caption finishing after close is returned unrecorded, with a warning.
- A title or abbreviation ("Prof.", "Gen.", "Ph.D.") no longer ends a read name's sentence: "signed by
  Prof. Niels Bohr" was cut to "Prof." and dropped.
- Eval prose matching: plural-only tag nouns (shorts, glasses, bangs, ...) match only themselves, so
  "short hair" no longer counts as the `shorts` tag.
- `/immich/pull` closes its Immich client on any setup error; a folder it cannot create (permission,
  disk full) is a clear 500.
- `workflows/curate_index.py caption`: a count-server failure keeps the caption, with `vlm_count: null`
  and the error logged with `stage: "count"`.
- A name after a reading verb no longer runs into the next sentence ("addressed to Henri Becquerel. Gold
  borders..." claimed "Henri Becquerel. Gold"), which no transcription would confirm.
- The `training` variant's random drops (augmentation) could take every fragment and leave only the
  trigger word, about once in 200 compositions for a short setting-only image. The first dropped fragment
  that fits now comes back. This also made `test_coherence::test_corpus_variants_pass_post_check` flaky.
- **`target_category` can select `training`, `training_prose` or `zeroshot`** (#136). Those names
  used to fall back to `identity`, so `/caption/folder` and `/caption/manifest` sidecars always held
  the identity caption. Every endpoint and `argus-lens caption --category` now accept them, and
  `final_caption`/`selected_category` report the chosen variant.

### Security
- **Pillow 13 is now the floor** (`Pillow>=13.0`, was `>=10.0`). 13.0.0 fixes a batch of decoder
  advisories, several reachable from `Image.open().load()` on an untrusted image, which is what
  `/caption`, `/caption/url` and `/v1` do: heap overflows in the JPEG and FlashPix decoders
  (GHSA-8g5g-8vmr-9782, GHSA-5x8w-8jj5-q52h), stale storage reuse in multi-frame loaders
  (GHSA-v9pv-5gc8-w2m6) and decompression-bomb bypasses. Images and installs resolve dependencies
  fresh, so rebuilding or reinstalling picks it up.
- `uv.lock` moves anyio to 4.16.0, filelock to 4.2.12, setuptools to 84.2.1 and torch to 2.15.0,
  past their open advisories.

## [0.14.0] - 2026-11-19

### Upgrading
- **argus-cortex 0.8.** Every cortex pin is now `>=0.8,<0.9`, and the base install takes
  `argus-cortex[remote]` (for `argus_cortex.net`).
- **URL-fetch exceptions changed type (breaking for code that catches them).** A non-2xx answer from
  `argus_lens.url_fetch.fetch_url` / `_load_image` raises `argus_cortex.net.FetchFailed`, not
  `httpx.HTTPStatusError`. A refused URL raises `argus_cortex.net.UrlRefused`; lens's own
  `argus_lens.url_fetch.URLRefused` is gone. Catch the cortex names instead.

### Changed
- Uploads are capped (`LENS_MAX_UPLOAD_MB`, default 50, per file): images on `/caption`,
  `/caption/batch` and `/caption/stream`, and the manifest on `/caption/manifest[/stream]`. A larger
  file is a 413.
- URL fetches and the admin token check now use argus-cortex 0.8's shared helpers (`argus_cortex.net`,
  `argus_cortex.auth`), and uploads are read through `argus_cortex.limits`. `LENS_URL_ALLOWED_HOSTS`
  keeps its meaning and also accepts `host:port` entries. `/admin/unload` is still open when
  `ARGUS_ADMIN_TOKEN` is unset; a missing or wrong token is still a 401, now with
  `WWW-Authenticate: Bearer` and the detail "bearer token required". The fetch exceptions changed type (see
  Upgrading).

### Fixed
- **Reconcile verifiers no longer run model-repo code without `HF_TRUST_REMOTE_CODE` (#131).** The
  `florence` verifier passed `trust_remote_code=True` even for the native weights; it now loads them
  natively, through the same loader as the Florence-2 caption backend. `molmo` needs remote code, so
  without `HF_TRUST_REMOTE_CODE=true` it is refused when built (a CLI usage error), instead of loading
  anyway. Set the flag to keep using it.
- Dropping an unread text claim matches it as a whole word: the claim "EXIT" no longer also removes
  a sentence about someone "exiting".
- `LENS_MAX_UPLOAD_MB=inf` (or `nan`) is refused at startup like any other non-positive cap.
- `curate_index.py assemble --refine-variants` reads `all` (or an empty list) as every variant, like the
  CLI, instead of refining none.
- Reconcile no longer crashes when a verifier returns `None` for a text claim (a name or quote the
  prose says it read); the claim is left as written, as for an empty transcript.

## [0.13.0] - 2026-11-16

### Upgrading
- **argus-cortex 0.6.** Every cortex pin is now `>=0.6,<0.7`. A browser page served from lens's own
  host:port may write only when that host is an IP literal or `localhost`. A server reached by a DNS name
  (`http://morpheus:8100`) must list that name in the new `LENS_TRUSTED_HOSTS` (comma-separated, no port),
  because a bare hostname match is what DNS rebinding forges. Origin-less callers (curl, curator, the iris
  broker) and origins in `LENS_CORS_ORIGINS` are unaffected.

### Added
- **Unchecked headcount claims (#87).** When the prose states one headcount and the tags state none (RAM++
  and other photo taggers), reconcile asks the verifier how many people are visible. On disagreement it drops
  the number instead of swapping in the verifier's ("a group of six soldiers" -> "a group of soldiers"), since
  neither model reading can be trusted over the other. New `detect_claims()`,
  `AttributeDispute.is_claim`, `ReconcileChange.verified` and `assembly.subjects.hedge_prose_count()`.
  `tag-prior` and `florence` abstain on count claims; `openai-compat` and `molmo` check them.
- **Unchecked text claims (#87).** Names and quoted strings the prose says it read (a quoted string, a name
  after a reading verb such as "signed by", or a titled name in a sentence about a diploma, sign or page)
  become one `text` claim. The verifier transcribes the image's text: `florence` runs its `<OCR>` task, and
  `openai-compat` and `molmo` are asked to transcribe. A claimed name the transcription doesn't contain, allowing
  for OCR noise, is dropped with its sentence ("details an event for Professor Henrik Bohr" on a diploma that
  reads Henri Becquerel). No legible text abstains, and one-sentence prose is kept. `tag-prior` abstains.
- **Self-contradicting Civil War side (#87).** Prose that names one side and the other side's uniform colour
  ("a Union Army soldier in a gray uniform") loses the side ("a soldier in a gray uniform"). It runs before
  the verifier with no model call, so it works with `tag-prior` too. The change is recorded as
  `kind: "affiliation"`, `source: "prose"`.
- **The argus-iris GPU broker (#118).** `ARGUS_GPU_COORDINATOR=broker` with `ARGUS_GPU_BROKER_URL`,
  `ARGUS_GPU_BROKER_TOKEN`, `ARGUS_GPU_TENANT_MANIFEST` (or `ARGUS_GPU_TENANT`) and
  `ARGUS_GPU_BROKER_FALLBACK` (`lease` by default) leases the GPU from iris. The `local`/`torch`/`wd14-gpu`
  extras pull in `argus-cortex[remote,yaml]` for the client. While iris has no lease routes, the lease comes
  from the fallback.
- **`gpu-tenant.yaml`**, lens's tenant manifest, shipped in the image at `/app/gpu-tenant.yaml`. It declares
  the `caption` kind (`interactive`) and `caption-batch` kind (`batch`, preemptible), plus the loaded model as
  an `argus-http` resident evicted through `POST /admin/unload` (`admin_auth`).
- Every GPU lease names its kind. Batch, stream, folder, manifest and Immich runs lease as `caption-batch`;
  `ArgusLens.caption()` takes `lease_kind=` (default `caption`).
- `docker-compose.yaml` passes the broker variables, `ARGUS_ADMIN_TOKEN`, `LENS_CORS_ORIGINS` and
  `LENS_TRUSTED_HOSTS`, and names the container `argus-lens` (`LENS_CONTAINER_NAME`) so iris's node agent can
  match it.

### Fixed
- The broker URL examples (`.env.example`, README) gave `http://morpheus:8120`, which a container cannot
  resolve; they now ask for an IP.
- A headcount inside a collective phrase ("a group of six soldiers") was not read as a count, so the
  tag-vs-prose `count` dispute and its rewrite skipped it (#87).

## [0.12.0] - 2026-11-15

### Upgrading
Breaking changes, most likely to bite first:
- **`argus-lens serve` binds `127.0.0.1`.** Pass `--host 0.0.0.0` to serve the network (the
  Docker images already do).
- **`POST /caption/url` refuses private/LAN addresses.** Name trusted hosts in
  `LENS_URL_ALLOWED_HOSTS`. A non-URL `image_url` is now a 400.
- **Manifest captioning needs `--source-root` / `LENS_SOURCE_PATH`**, and every manifest image
  must resolve inside it.
- **`/v1/chat/completions` takes only inline `data:` images** (max 50 MB); `http(s)` URLs are a
  400.
- **The `openai-compat` default prompt is `straightforward`**; set
  `ARGUS_OPENAI_COMPAT_PROMPT=detailed` for the old one.
- **RAM++ with a custom `repo_id`** under `model_dir` / `RAM_MODEL_DIR` loads from
  `<dir>/<org>--<name>/`; move a flat custom checkpoint there.
- **Replay**: a sha256 with no recording is a 404 (`ReplayMiss`), with no fallback to the URI.

### Security
- Release-review fixes (#117):
  - `ARGUS_ALLOWED_BACKENDS` / `--allow-backend` now also pins `/v1`: a model whose backend is
    not allowed is neither listed nor accepted (404 `model_not_found`).
  - URL fetches have a 120 s total deadline, so a host trickling bytes can't hold a worker.
  - An upper-case `HTTP(S)://` URL is fetched under the SSRF policy, never read as a file path.
- **Audit hardening** (ai-code-auditor nightly, 43 packs):
  - `/caption/url` no longer echoes raw fetch errors. Transport failures say "could not fetch
    image_url" (and are logged), HTTP errors give only the status code, and unexpected
    captioning failures are a generic 500.
  - `/v1/chat/completions` refuses inline `data:` images over 50 MB (413 `image_too_large`) and
    malformed base64 (400 `invalid_image`), checking the size before decoding.
  - `FilesystemSource` no longer reads outside its root (`..`, absolute paths, symlinks pointing
    out), and `list_assets` skips files whose target is outside the root.
  - The Immich connector drops `x-api-key` once a redirect leaves the configured host.
  - CSV export prefixes cells starting with `=`, `+`, `-`, `@`, tab or CR with `'` (formula
    injection).
- **Manifest captioning is confined to the source root** (audit pack-argus-lens-02858f2bfe).
  `/caption/manifest[/stream]` now needs `--source-root` / `LENS_SOURCE_PATH` (400 otherwise),
  like `/caption/folder`. `export_root` must lie inside it, and a row whose `abs_path` or
  `export_root/exported_path` resolves outside it (symlinks included) is a per-row error. A
  crafted manifest could otherwise read any image back through its caption, or write
  `.txt`/`.xmp` sidecars into any writable directory. **Breaking** for callers that captioned
  manifests without a source root, or with images outside it.
- **`/v1/chat/completions` no longer fetches `http(s)://` image URLs** (SSRF, audit
  pack-argus-lens-6e37a7b307). Such a URL is a 400 (`remote_url_not_supported`); send the image
  inline as a `data:` URI, as Frigate does.
- **`POST /caption/url` is fenced against SSRF** (#110). A URL whose host resolves to a
  private, loopback, link-local, CGNAT, multicast or reserved address, or that redirects to one,
  is a 400 and no connection is made. Lens connects to the IP it checked (stops DNS rebinding),
  re-checks every redirect hop (at most 5) and caps the body at 50 MB. `LENS_URL_ALLOWED_HOSTS`
  names trusted LAN hosts; `LENS_URL_FETCH=off` refuses every URL. A non-`http(s)` `image_url`
  is now a 400: it used to be opened as a server-side file path. **Breaking** for callers that
  caption from LAN URLs (add the host to `LENS_URL_ALLOWED_HOSTS`). The guard sits in
  `_load_image`, so library calls with a URL get it too.
- **The `.txt` exporter refuses names that escape its output directory** (audit
  pack-argus-lens-1da399c6fb). An absolute name, a `..` part, or a sidecar resolving outside
  the directory raises `ValueError` before anything is written.

### Fixed
- Release-review fixes (#117): a first request for another `backend` builds and probes it off
  the event loop; `/caption/stream` names duplicate filenames `a.png#2` like `/caption/batch`;
  `/v1` accepts line-wrapped base64 again.
- `import argus_lens` works in a source tree that was never built or installed (no generated
  `_version.py`). The version falls back to the installed metadata, then `0.0.0+unknown`. This
  lets the ai-code-auditor's `validate_patch` sandbox run the test suite instead of lint only.
- Audit fixes (assembly, backends, server, workflows):
  - Captions no longer get doubled terminal punctuation (`..`, `?.`). Training prose keeps
    one-word descriptor clauses ("barefoot") that identity suppression didn't create. 16-bit
    greyscale images (`I;16B/L/N`, `La`) are detected as monochrome.
  - Refine: the monochrome hue check works per sentence and matches tags by whole word; an
    underscored trigger word (`ohwx_woman`) survives photo list rewrites; an unrelated HTTP 400
    no longer permanently disables `reasoning_effort` (it retries without it first).
  - Model registry: `clear()` no longer frees models still in use or loading (they are freed at
    their last release), a release after a reload can't corrupt the new model's refcount, and a
    failing `.cpu()` is logged while the CUDA cache is still emptied.
  - RAM++ with a non-default `repo_id` under `model_dir`/`RAM_MODEL_DIR` uses
    `<dir>/<org>--<name>/` (move a flat custom checkpoint there). WD14 downloads into a user
    `model_dir` go to `<model_dir>/<repo-name>/` and never replace an existing tag CSV.
  - Replay: a sha256 with no recording is a `ReplayMiss`; the URI fallback runs only when no
    sha256 is given, so a changed file can't get a stale caption.
  - Replicate honours an explicit `api_key` over `REPLICATE_API_TOKEN` without writing the
    environment, and joins streamed tokens without extra spaces.
  - `ram-vocab build` keeps finished descriptions on failure (`descriptions.partial.json`;
    re-run with it to resume).
  - `argus-lens caption <file> -o PATH` writes exactly `PATH`.
  - `caption_batch` decodes one image at a time; `/v1` builds engines off the event loop;
    `GET /folders` skips unreadable subfolders; manifest rows containing U+2028/U+2029/U+0085
    parse.
  - `workflows/curate_index.py`: a torn last JSONL line is skipped, "no one"/"nobody" counts
    as 0, and `export` resolves a relative `source_root` and replaces dangling or stale links.
- **Refine no longer accepts an empty identity rewrite** (#104). An empty `identity` answer
  counted as "nothing of this category" and blanked `final_caption`. It is now rejected and
  retried, and the deterministic variant is kept. Other category variants still accept an empty
  "none visible" answer.

### Added
- **Headcount and expression contradiction checks** (#87).
  - Tag reconciliation drops a `smile`/`laugh`/`grin` tag when the prose describes a different
    expression (tongue out, frowning, crying, a serious face) and never mentions smiling. This
    fixes RAM++ `smile` on the Einstein tongue photo.
  - The contradiction detector, shared by eval and `reconcile`, gains a `count` dispute: an exact
    tag headcount against the one headcount the prose states. `tag-prior` and the VQA verifiers
    adjudicate it, and the rewrite changes only the number ("six soldiers" → "three soldiers").
  - The prose headcount parser recognises more plural nouns ("soldiers", "figures", "officers",
    "hikers", …).
- **Per-request backend selection** (#107, for argus-studio#69). Every caption endpoint takes an
  optional `backend` (form field or JSON key). Omitted, the server default captions, as before.
  An unknown or unavailable backend is a 400 that carries its `reason`; the server never falls
  back to another backend. A switched-to backend gets its own lazily built engine (same
  recorder, refiner and idle unload). `--allow-backend` / `ARGUS_ALLOWED_BACKENDS` pins the
  names a request may pick; the default is always allowed.
- **The default backend is named without captioning**: `/health` gains `backend`,
  `allowed_backends` and `gpu.resident`; `/backends` becomes `{default, allowed, backends}`, and
  each entry gains `allowed`.

### Changed
- **`argus-lens serve` binds `127.0.0.1` by default** (audit). Pass `--host 0.0.0.0` to expose
  it on the network; the Docker images already do.
- `CaptionTargetProfile` built without an explicit `token_budget` uses its `target_backend`'s
  budget (Flux/SD3 200) instead of always SDXL's 60. `resolve_target_profile` is unchanged.
- `/caption/batch` keys uploads that share a filename as `name`, `name#2`, `name#3`, … instead of
  letting later ones overwrite earlier results.
- **The `openai-compat` default prompt is now `straightforward`** (#104), replacing `detailed`
  ("Describe this image in detail."). On the 205-photo Lightbox set with `qwen3-vl:2b-instruct`,
  `detailed` wrote editorial copy (mood words, "This image shows …" openers) at about twice the
  length. `straightforward` cut that wording about 5x without `grounded`'s rule-following slips.
  Set `ARGUS_OPENAI_COMPAT_PROMPT=detailed` to keep the old prompt.
- **Assembly drops editorial prose** (#104). A sentence that is only mood or meta commentary
  ("The overall atmosphere is peaceful", "This is a detailed description of the image",
  "The image evokes a sense of …"), and a mood sub-clause ("…, creating a serene scene"), is
  removed before it reaches any variant and is listed in `removed_phrases`. A sentence that also
  names a count, colour or position is kept, and prose that is all editorial is left alone.
  "This is a photograph of …" openers are now stripped like "The image shows …".
- `GET /backends` wraps the backend map with `default` and `allowed` (the map itself is still
  under `backends`). Its `hybrid` entry now reports wd14 + florence2 availability instead of
  always `available: true`.
- `POST /admin/unload` unloads every resident engine, including switched-to backends.

## [0.11.0] - 2026-11-13

### Added
- **`grounded` prompt preset for small VLMs** (#94, refs #87/#83). `--prompt grounded` or
  `ARGUS_OPENAI_COMPAT_PROMPT=grounded`: the `straightforward` wording minus "confident,
  definite language". It asks for counts only of things counted one by one, quoted text only
  when every letter is legible, no army/side/organisation unless written, and no object colours
  in a black-and-white image. Opt-in: a CPU run with `qwen3-vl:2b-instruct` fixed the named
  #87 slips but added new failure modes (see #87), so `straightforward` stays the default.
- **Tag reconciliation** (`assembly/tag_reconcile.py`, #92, fixes #83/#84/#85). Before
  bucketing, tags are checked against the prose. A `girl`/`boy` tagged alongside
  `woman`/`man` is dropped unless the prose names a child. `beard` becomes `mustache` when the
  prose names only a moustache. On a monochrome image (`is_monochrome`, Pillow only), bare
  `black`/`white`/`grey` tags fold into `monochrome`. `raw_tags` is unchanged; `metadata`
  gains `reconciled_tags`, `tag_reconcile` and `monochrome`.
- **`metadata["empty_categories"]`** (#93) lists the categories whose variant was padded from
  other buckets, so a UI can mark them.
- **Reference docs** (#99, refs #96): `docs/caption-result.md` (every `CaptionResult` field
  and `metadata` key), a generated `docs/cli.md` (`make docs-cli`), a prompt-preset table, and
  env var tables for openai-compat and refinement. The README links the Lightbox demo.
- **`/health` advertises write capabilities** (#78): `read_only`, `immich` and
  `immich_write_back` booleans, so Studio can disable a control before a write is refused.
- **Read-only mode.** `serve --read-only` or `LENS_READ_ONLY=1` refuses sidecar/XMP
  writes, `/immich/pull` and Immich write-back with a 403. Captions returned in the
  response still work.
- **`include_buckets` on batch captioning** (#79): `/caption/folder` and both manifest
  endpoints add `metadata.buckets` to each row when asked. Off by default to keep large
  batch payloads small.
- **A new argus-cortex rebuilds the published image.** `release.yml` also runs on
  the `cortex-released` dispatch argus-cortex's release sends: only the image job runs,
  rebuilding the newest final `v*` tag without cache and republishing its tags, so the
  image picks up the cortex its pyproject range now resolves to.
- **Lens records captions into the cortex lineage store** (`argus_lens.lineage`, `[lineage]` extra).
  With `LENS_RECORD_LINEAGE=1` and `CORTEX_PG_URL`, every live caption from `serve` and
  `argus-lens caption` becomes a `source_asset` (keyed on the original bytes' sha256) plus a
  `caption` row, in one transaction, through `argus_cortex.store`. With `CORTEX_S3_*` set the
  original bytes also go to the blob store. This is the writer for the tape that `--backend replay`,
  argus-lightbox and argus-halo read; until now nothing in the suite wrote it.
  - Opt-in via its own flag: a replay host sets `CORTEX_PG_URL` too and must not write to the tape it
    serves. The flag without `CORTEX_PG_URL`, or a value that isn't true/false, is a startup error.
  - Replayed captions, the `/v1` (Frigate) endpoints and pre-decoded PIL inputs are never recorded.
  - A failed write is logged and the caption is still returned.
  - `ArgusLens(recorder=...)`; `ImageAsset` carries the original bytes (`data`, not part of equality).
  - The Docker image installs the extra; `docker-compose.yaml` passes `LENS_RECORD_LINEAGE` and
    `CORTEX_*` through.

### Fixed
- **`training_prose` no longer cuts sentences mid-phrase** (#91, fixes #88). Identity
  phrases with coordinated adjectives ("a woman with light-colored, wavy hair") are removed
  whole. Sentence splitting ignores initials and quoted text (`"J.T. GUARDS."`). CLIP targets
  keep at most two sentences, as refine already did.
- **Refine rejects comma-less and dangling list rewrites** (#90, fixes #86): `man beard officer
  soldier` and `woman wearing` are now flagged and retried, falling back to the
  deterministic draft.
- **Refine no longer brings back tags that reconciliation dropped** (#92), and on a monochrome
  image it rejects colour words the inputs don't state.
- **Lighting and action prose reach their buckets** (#93, fixes #89). There are more lighting
  and action hint words. Prose sentences split where they turn to the lighting. RAM++'s
  `writing`/`painting` tags no longer count as actions.
- **Packed captions no longer read as over budget** (#80). Assembly (`training`,
  `zeroshot`, `training_prose`) now checks each fragment against the whole caption so
  far, trigger word included, using the same `estimate_tokens` that refine,
  `token_budget_adherence` and Studio use. It used to add up per-fragment estimates,
  which rounded down each fragment and skipped the comma after the trigger, so 30
  one-word tags packed at 59 tokens measured 68. Tag-heavy variants may now keep a
  fragment or two fewer.

### Changed
- **The GPU coordinator is now the suite's shared `argus_cortex.gpu`** (`argus-cortex>=0.4.3,<0.5`).
  `argus_lens.gpu` re-exports it and keeps lens's own per-backend footprint estimates.
  - The `lease` lock defaults to `<tempdir>/argus-gpu.lock` (was `argus-lens-gpu.lock`), the same file
    argus-curator takes, so the two serialise without configuration on one host. **Superseded in 0.18.0 and
    0.19.0:** Do not use a world-writable `/tmp` lock path or mount `/tmp/argus-gpu`, as any local account can
    plant or hold the lock and stall every GPU job on the host. Keep the lock in `/run/argus-gpu`,
    `root:argus` mode `2770`, made by the tmpfiles.d line `d /run/argus-gpu 2770 root argus -`; see
    [docs/gpu-sharing.md](docs/gpu-sharing.md).
  - The lease now honours `min_vram_mb`: after taking the lock it waits until NVML reports that much
    free VRAM, which accounts for ComfyUI/Ollama. Lens asks for its footprint only when the model has
    to load; a resident model takes the lock with no VRAM wait (it would otherwise wait on its own
    weights). Without NVML the wait is skipped. `nvidia-ml-py` comes with the `local`, `torch`,
    `wd14-gpu` and `all` extras (via `argus-cortex[gpu]`).
  - New `ARGUS_GPU_DEVICE` selects the card the VRAM wait probes.
  - `docker-compose.yaml` mounts the shared lock directory (`ARGUS_GPU_LOCK_DIR`, default
    `/tmp/argus-gpu`) at `/run/argus-gpu`, matching argus-curator's compose (**superseded in 0.18.0 and
    0.19.0** for `/run/argus-gpu`, `root:argus` mode `2770`).
- **`--cors` now trusts only the localhost dev frontend** (`http://localhost:3000`,
  `http://127.0.0.1:3000`), matching argus-curator; it used to allow every origin. New
  `--cors-origin` (repeatable) / `LENS_CORS_ORIGINS` name other origins, and `--cors-any` is a
  credential-less wildcard for reads (a `*` in the list means the same). `create_app` gains
  `cors_allow_any`. The `server` extra adds `argus-cortex[server]`.

### Removed
- **The `gothmog` coordinator** (`GothmogCoordinator`, `GOTHMOG_URL`, `GOTHMOG_API_KEY`). The suite's
  lease covers host-wide GPU sharing; `ARGUS_GPU_COORDINATOR=gothmog` now raises at startup.
- `LocalLeaseCoordinator`: use `LeaseCoordinator` (cortex's).

### Security
- **Cross-site writes are refused** (`argus_cortex.server.WriteGuard`, as in argus-curator, forge and
  proof). The caption endpoints have no auth and write sidecars, and CORS never stopped a
  no-preflight `multipart/form-data` POST from another site. Every POST/PUT/PATCH/DELETE carrying an
  `Origin` that is neither the request's host nor allow-listed now gets a `403`, with or without
  `--cors`. Requests with no `Origin` (curl, argus-curator, Frigate) and same-host UIs (a reverse
  proxy such as argus-halo's) are unaffected.

## [0.10.0] - 2026-10-26

### Changed
- **LLM refinement is now on by default (opt-out)** (#72) in `argus-lens serve` and `argus-lens caption`.
  It rewrites **every** variant (the categories as well as `training`/`training_prose`/`zeroshot`) with
  `qwen3:8b` on local Ollama unless `ARGUS_REFINE_MODEL` / `ARGUS_REFINE_BASE_URL` say otherwise.
  Disable it with `ARGUS_REFINE=off` or `--no-refine`. `ARGUS_REFINE_VARIANTS` / `--refine-variants`
  still narrow the list (`all` is the default). The `Refiner` library default is unchanged (the two
  training variants); pass `variants=None` for all.
- An unreachable refine endpoint fails fast (5 s connect timeout) and refinement is skipped for 60 s
  (`metadata["refine"]["skipped"] = "unavailable"`), so a missing LLM doesn't stall captioning.
- `training_prose` rewrites for CLIP targets (SDXL, SD1.5) ask for one or two concise sentences
  within the CLIP budget, and a rewrite with more than two sentences is rejected and retried with
  feedback. T5 targets (Flux, SD3) still allow up to four.
- List rewrites for photo targets ask for plain spaced phrases, and underscores are replaced with
  spaces (the LLM copied WD14's booru tags). Anime targets keep booru-style tags.

### Fixed
- A lighting rewrite of "day, sunlight" as "daylight" was rejected as ungrounded and fell back to the
  deterministic caption. A few lighting and placement words (`daylight`, `lit`, `sits`, `hangs`…) are
  now allowed glue.

## [0.9.0] - 2026-10-26

### Added
- **RAM++ vocabulary packs** (#62): custom tags without retraining. `argus-lens ram-vocab build`
  writes 51 descriptions per tag with any OpenAI-compatible LLM (upstream's prompts; defaults to the
  `ARGUS_REFINE_*` endpoint) or takes supplied descriptions, embeds them with CLIP ViT-B/16 via
  `transformers`, and writes a pack (`manifest.json` + fp16 `embeddings.safetensors` +
  `descriptions.json`). `RamBackend(vocab_packs=[...])` / `RAM_VOCAB_PACKS` appends pack tags to the
  built-in 4585 (a pack tag replaces a built-in duplicate; a tag in two packs is an error);
  `builtin_vocab=False` uses packs alone. Pack tags default to threshold 0.5 (upstream's open-set
  value), overridable per tag, and report `source="ram:<pack>"`. `ram-vocab inspect` summarises a pack.
  `safetensors` is now listed in the `[torch]` extra.
- **`annotate_image()` on every backend** (#57). `CaptionBackend` now provides a default that wraps
  `caption_image()` by output kind: taggers (`emits_tags`) get their comma string split into
  unscored `Tag`s, everything else is returned as `prose`. WD14 overrides it to keep its real
  per-tag probabilities (as RAM++ already did), and `hybrid` returns the tag stage's scored tags
  plus the prose stage's prose, so scores survive into provenance in every mode.
- `region_to_normalized()` / `region_to_mwg_area()` helpers in `backends/output.py`: convert a
  region to 0–1 coordinates, or to the centre-based MWG area `argus_cortex.xmp.XmpRegion` uses.

### Changed
- **`Region` is now `tuple[float, float, float, float]`** (#58): `(x1, y1, x2, y2)` in absolute
  pixels of the source image (origin top-left), unrounded, which is what Florence-2 `<OD>` and most
  detectors emit. Normalised coordinates are derived where the image size is known. No backend
  emitted regions yet, so nothing changes on the wire.

### Fixed
- **`unload()` now frees registry-cached models** (#63). `wd14`, `florence2`, `blip2` and `ram`
  implemented `unload()` as a no-op, so `engine.unload()`, the idle reaper and `/admin/unload`
  reported success while the model stayed in VRAM until the registry's own idle sweep (up to
  `ARGUS_MODEL_IDLE_SECONDS`, default 300 s). `ModelRegistry.evict(key)` frees an unreferenced
  model immediately; `LocalBackend.unload()` evicts the keys that backend acquired, and leaves a
  model another caption is still using in place for the next unload.
- **First-use weight downloads no longer hold the GPU lease** (#64). A new `prefetch()` hook
  (WD14 model, RAM++ checkpoint, Florence-2 / BLIP-2 HF snapshot) runs once per engine *before*
  the coordinator lease, so a multi-GB download no longer blocks other GPU tenants.

## [0.8.0] - 2026-10-25

### Added
- **RAM++ photo tagger** (`ram`, #60). The RAM++ scaffold is now a working backend: an
  inference-only, torch-only port of recognize-anything's Swin-L RAM++ (vendored under
  `backends/_ram/` with its Apache-2.0 licence; no timm/transformers/torchvision/fairscale),
  loading `xinyu1205/recognize-anything-plus-model` unchanged (`weights_only=True`, auto-downloaded
  to `~/.cache/ram_plus/`, or `RAM_MODEL_DIR`). `annotate_image()` returns scored tags that clear
  RAM++'s calibrated per-tag thresholds (or a uniform `threshold=`), highest first. Selectable as
  `ram`, `hybrid:ram+florence2` and `hybrid:ram+openai-compat`. Reproduces upstream's published
  demo output exactly in fp32 and fp16; ~740 MB peak VRAM, ~50 ms/image on an RTX 3090.
- `CaptionBackend.emits_tags`: taggers set it so a standalone run feeds the assembly pipeline's
  tag side. Previously only `style == "anime"` or the name `wd14` did, so a photo-style tagger's
  output was treated as prose.

### Changed
- `RamBackend(threshold=)` now defaults to `None` (RAM++'s per-tag thresholds) instead of `0.35`.
- `RamBackend(model_id=)` is now `repo_id=`, so a hybrid's `--model-id` (the prose model) no longer
  becomes RAM++'s checkpoint repo. A non-default repo caches under `~/.cache/ram_plus/<org>--<name>/`.
- Model downloads (WD14, RAM++) go to a unique temp file that is removed on failure.
- The GPU lease estimate for `ram` is 1000 MB (measured), down from a 2000 MB guess.
- `docker-compose.yaml` persists `~/.cache/ram_plus`, so containers don't re-download the 3 GB
  RAM++ checkpoint.

## [0.7.0] - 2026-10-25

### Changed
- **XMP sidecars now merge instead of replace.** The XMP writer moved to
  `argus_cortex.xmp` (the suite's one implementation, shared with
  argus-curator), and `argus-cortex>=0.3.0` is now a dependency. `XmpSink` and
  the `write_xmp` endpoints replace only `dc:subject` / `dc:description` (latest
  write wins) and preserve everything else in an existing sidecar — Lightroom
  ratings, GPS, develop settings, curator face regions. Empty keywords / caption
  leave the existing value alone.
- **`xmp_overwrite` now defaults to `false` and means "discard and rewrite".**
  `false` merges (previously: per-image error on an existing sidecar); `true`
  discards the existing sidecar (previously the default). `XmpSink.write`
  no longer raises `FileExistsError`; an existing sidecar that isn't valid XMP
  raises `argus_cortex.xmp.XmpError` (a per-image error on the endpoints) and
  is left untouched.

### Fixed
- `BackendOutput.tag_string` drops empty / whitespace-only tag labels instead
  of emitting stray `", ,"` entries into the caption.
- `BackendOutput.to_caption_string` falls back to the tags when `prose` is
  whitespace-only, rather than returning a blank caption.
- The tag score threshold is now one rule (`Tag.passes`) shared by the
  flattened caption and the provenance `included` flag, so they can't disagree.

## [0.6.0] - 2026-10-24

### Added
- **Curate-index workflow** (`workflows/curate_index.py`, documented in
  `workflows/README.md`) — inventory → caption once → assemble per target →
  tag index + groups + identity QA → query → kohya-style export, for libraries
  laid out as `<name>/pics/<shoot_id>/*.jpg`. Resumable, content-hash keyed,
  and settings-locked via `run.json`; every stage after `caption` recomputes
  from the stored raw model output.
- **Index metadata on every `CaptionResult`** — `metadata["buckets"]` holds the
  un-truncated per-category fragments split by source (`tags` / `prose`), with
  hint-less fragments in a separate `unclassified` list instead of the identity
  fallback; `metadata["subjects"]` holds a headcount estimate from tagger
  headcount tags (`2girls`, `multiple_boys`, `solo_focus`, `no_humans`) cross-checked
  against the prose (`count`, `multiple`, `agree`, `evidence`).
- **`training_prose` variant** — sentence-form training caption for T5 targets
  (Flux, SD3): identity clauses and "with … hair/eyes" phrases excised,
  sentences kept whole under the target's token budget.
- **Coherence post-check** (`argus_lens.assembly.coherence`) — every variant is
  repaired at the end of assembly (openers, markdown, hedging, dangling words,
  orphan and subjectless sentences, duplicate/absorbed tags); `check_caption()`
  exposes the same rules as a QA gate.
- **LLM refinement** (`argus_lens.refine`) — `Refiner` + `OpenAICompatRewriter`
  rewrite selected variants with any OpenAI-compatible chat model; a rewrite is
  accepted only if it passes the post-check plus identity, budget and grounding
  rules, with one feedback retry and a deterministic fallback. `ArgusLens(refiner=...)`,
  CLI `--refine-model/--refine-url/--refine-variants/--refine-image`.
- **Recursive directory captioning** — `caption_directory(recursive=True)` /
  CLI `--recursive`; results keyed by relative path so equal filenames in
  different folders stay distinct, and `.txt` sidecars land beside their images.
- **openai-compat prompt presets** — `prompt=` / `ARGUS_OPENAI_COMPAT_PROMPT` /
  CLI `--prompt` accepts `detailed`, `straightforward`, `descriptive`, `booru`,
  `count` or literal text; optional `temperature`.
- **Server env configuration** — `argus-lens serve` (and the Docker image)
  enables refinement from `ARGUS_REFINE_MODEL` / `ARGUS_REFINE_BASE_URL` /
  `ARGUS_REFINE_API_KEY` / `ARGUS_REFINE_VARIANTS` / `ARGUS_REFINE_IMAGE`, and
  idle VRAM release from `ARGUS_IDLE_UNLOAD_S` (for hosts shared with e.g. ComfyUI).
- **Selectable WD14 v3 tagger** — `model_repo=` / `WD14_MODEL_REPO` / CLI
  `--wd14-repo` (e.g. `SmilingWolf/wd-eva02-large-tagger-v3`), cached per repo.

### Changed
- **Category hints match whole words.** Hints previously matched as
  substrings, so `hair` fired inside `chair`, `hat` inside `that`, `age` inside
  `image`, `tee` inside `street`. Plurals and underscored tags still match.
  Category vocabularies were expanded (jewellery, swimwear, furniture, weather,
  venues, poses, activities), so fewer tags fall back to identity.
- **Each category variant leads with its own category** (the `setting` caption
  opens with the setting, not with hair colour).
- **Prose enrichment lifts only modifier+noun compounds** (`knit_sweater`,
  `wooden_bench`) from non-identity, filler-stripped clauses. Loose words
  (`wearing`, `next`, `shows`) and identity compounds (`red_hair`) no longer
  leak into the training caption.
- **Unclassified tags (objects) reach training captions** as low-priority fill
  instead of being dropped with the identity bucket.
- Headcount tags (`2girls`, `multiple_*`) no longer land in the identity
  bucket; they still appear in the zero-shot variant.

### Security
- **eMudhra/emSign CA incident.** Outbound TLS now requires `certifi>=2026.10.19`,
  which no longer trusts the compromised emSign intermediates. `uv` is required
  at `>=0.13.5` (fixed trust store, and managed CPython builds that bundle pip
  26.2.2). Docker images distrust emSign ECC Root CA - G3 and the Comodo AAA
  cross-sign in the system store, then install hash-pinned pip 26.2.2 before
  any other package. PyPI publishing uses
  `pypa/gh-action-pypi-publish` v1.14.3, which vendors a fixed sigstore.
  See https://discuss.python.org/t/109576.

### Fixed
- `hybrid:<tag>+<prose>` passed every engine kwarg to both stages, so
  `hybrid:wd14+openai-compat --base-url/--model-id` crashed WD14 with a
  `TypeError`. Backends now receive only the arguments their constructor accepts.
- `docker-compose.yaml` did not pass `ARGUS_OPENAI_COMPAT_BASE_URL` /
  `ARGUS_OPENAI_COMPAT_MODEL` into the container, so a containerised server
  could not reach a remote OpenAI-compatible endpoint. The WD14 cache mount is
  now writable so a non-default `WD14_MODEL_REPO` can download.

## [0.5.0] - 2026-07-22

### Added
- **`replay` backend** — serves recorded captions straight out of the cortex
  Postgres lineage store (`CORTEX_PG_URL`) instead of running a model, so a
  GPU-free box (or the public argus-halo demo) can re-enact genuine captured
  output with **no GPU and no external API** (#45). Each request is keyed by the
  source image's sha256 — the content id cortex records on `source_asset` — so
  the engine hashes the bytes it ingests and returns the recorded
  `CaptionResult` **verbatim** (variants included), bypassing the assembly
  pipeline so profile knobs can't re-mangle captured output. An asset with no
  recorded caption is a `ReplayMiss` — HTTP 404 on the single `/caption`, and a
  per-item error on the multi-image paths (see below) — not a silent fall back
  to a live model. Reads the documented lineage schema directly (no `argus-cortex`
  dependency); `psycopg` lives behind the new `argus-lens[replay]` extra. Select
  it with `--backend replay` / `ARGUS_BACKEND=replay`.
- **Curator manifest 2.0 support on the manifest endpoints** —
  `POST /caption/manifest` and `POST /caption/manifest/stream` accept an
  optional `export_root` form field (the directory the curator exported into —
  the manifest itself sits at `<export_root>/manifest.jsonl`). Rows carrying
  `exported_path` (the 2.0 normative locator, already de-collided for
  flattened exports) are then read from `export_root / exported_path` (confined
  under the root — an absolute or `..`-laden `exported_path` is a per-row error,
  not an escape), which stays valid for `mode=move` exports and cross-host
  handoffs where `abs_path` points at a moved-away or unreachable source.
  Without `export_root` (or on
  pre-2.0 rows without `exported_path`) behaviour is unchanged: images are
  read from `abs_path` (shared volume with the curator). An `export_root`
  that is not an existing directory is a single 400 instead of N per-row read
  errors, and rows declaring a `manifest_version` outside the supported
  1.x/2.x majors are rejected with 400 naming the offending line, so a future
  incompatible major fails loudly instead of being misread.

### Changed
- **Engine `_load_image` now returns an `ImageAsset`** (name + original-bytes
  sha256 + source uri) alongside the decoded image, so the ingested content
  identity survives to the backend (this is what the replay lookup keys on).
  `caption_batch` / `caption_stream` gained an optional `names=` argument to set
  result keys when the source loses its filename (e.g. raw upload bytes); the
  server's `/caption/batch` and `/caption/stream` now pass original bytes plus
  filenames, which also fixes uploaded-image results collapsing under a shared
  name.
- **Replay misses are handled per image** on the multi-image paths (#48): one
  un-recorded asset no longer aborts the whole request. `/caption/batch` returns
  `200` with the captions that resolved plus an `errors` `{name: reason}` map;
  `/caption/stream` emits one error line for the miss and keeps streaming the
  rest; `argus-lens caption <dir> --backend replay` skips missing images (no
  sidecar), reports them, and captions the rest. The engine's `caption_batch` /
  `caption_directory` gained an `on_miss` callback (fail-fast when omitted), and
  `caption_stream` now yields `(name, ReplayMiss)` for a miss instead of raising.

## [0.4.0] - 2026-07-09

### Added
- **GPU lifecycle + capacity coordinator** — makes argus-lens a well-behaved
  tenant on a shared GPU; both mechanisms are opt-in and no-ops by default, so
  existing behaviour is unchanged. (#37, #38)
  - Lifecycle: `ArgusLens.unload()` / `unload_if_idle(ttl)` / `close()` with
    lazy reload on the next caption, an optional idle reaper (`idle_unload_s=`),
    and `vram_status()` (backend, loaded, coordinator, `free_vram_mb`, idle_s)
    plus a pre-load low-VRAM warning. Server: `GET /health` gains a `gpu` block
    and `POST /admin/unload` frees the model.
  - Coordinator: new `argus_lens.gpu` package — `GpuCoordinator` protocol with
    `NullCoordinator` (default), `LocalLeaseCoordinator` (POSIX `flock`, one
    heavy job at a time), and `GothmogCoordinator` (acquire/release against a
    `/v1/gpu/capacity` API). Selected via env (`ARGUS_GPU_COORDINATOR`,
    `GOTHMOG_URL`, `GOTHMOG_API_KEY`, `ARGUS_GPU_LEASE_PATH`); the engine wraps
    inference in the lease, sized by a per-backend VRAM estimate, and cloud
    backends bypass it.
  - Env knobs: `ARGUS_GPU_MIN_VRAM_MB` overrides the per-backend footprint the
    lease requests; `ARGUS_GPU_LEASE_TIMEOUT_S` caps how long the lease waits
    for a slot, raising `GpuLeaseTimeout` (a `TimeoutError` subclass) so callers
    can distinguish "no GPU slot" and back off.
- **VQA reconciliation cross-check** — detects attributes where Florence prose
  contradicts WD14 tags (colour/pose hallucinations), asks a pluggable
  `AttributeVerifier` to adjudicate, and rewrites the prose to match. Verifiers,
  selectable via `--reconcile`: `tag-prior` (model-free, deterministic default),
  `openai-compat` (VQA over any served vision model), `florence` (grounds the
  subject and samples the region's pixels), and `molmo`. Verifier errors are
  caught so a flaky verifier never breaks captioning; no verifier → inference
  unchanged. Exposed on the `caption` and `eval` CLI commands. (#36)
- **`argus-lens eval` — caption quality harness** — a reference-free-first
  evaluation package (`argus_lens.eval`) so quality-affecting changes can be
  judged by numbers. The flagship metric (tag↔prose contradiction) needs no
  ground truth and runs on any image folder; a JSONL manifest additionally
  unlocks tag-coverage recall and reference CLIPScore (behind the new `eval`
  extra). Emits a plain-text scorecard + JSON, with a baseline regression gate
  (`--baseline`, `--fail-on-regression`) for CI. (#35)
- **User-tunable tag↔prose balance presets** — a single axis controlling how
  much prose survives hybrid tag+prose fusion, exposed as named presets
  (`tags`/`keywords`/`balanced`/`descriptive`/`prose`) and a continuous
  `prose_bias` (0.0 = pure tags .. 1.0 = full prose). `balanced` reproduces the
  prior default, so behaviour is unchanged by default. Threaded through the
  engine, all `/caption*` server endpoints, and `--hybrid-preset` / `--prose-bias`
  CLI flags; advertised on `/profiles` for UI pickers.
- **`GET /health`** — service liveness/identity probe returning
  `{status, service, version, source_root}`, mirroring argus-curator's shape.
- **`GET /profiles`** — exposes the caption taxonomy (`assembly_profiles`,
  `target_styles`, `target_categories`, `target_backends`, `token_budgets`)
  derived from the registry and `types.py`, so UIs no longer hardcode it. The
  trunk assembly pipeline is registered as the `lora_training` profile, so
  `assembly_profiles` reflects what actually ships.
- **Immich HTTP endpoints** — the server now wraps the Immich connector,
  configured via `IMMICH_URL`/`IMMICH_API_KEY` (read per request; without them
  the endpoints return 503 and the rest of the server works normally; upstream
  transport failures *and* garbled/unexpected Immich responses map to 502):
  - `GET /immich/albums` — list albums with asset counts.
  - `POST /immich/pull` — download an album's originals (or a subset via
    `asset_ids`) into a folder under the source root, streaming NDJSON
    progress. Downloads run a few at a time over a pooled connection and land
    via temp file + atomic rename (an interrupted write never leaves a
    truncated image). Existing same-name files are skipped; two assets sharing
    a basename within one request are a per-asset error, not a silent skip;
    files `/caption/folder` cannot caption (e.g. HEIC/DNG originals) carry a
    `warning` on their progress line. `asset_ids: []` selects nothing, and ids
    not in the album are a 404.
  - `POST /immich/caption/stream` — caption album assets in memory (no disk
    writes), streaming NDJSON progress, optionally pushing captions back to
    Immich (`write_back`) as description + tag keywords; when only the
    write-back step fails, the progress line keeps `final_caption` alongside
    `error` (the caption was computed, and the description may already be set
    in Immich).
- **`write_xmp` option on the captioning endpoints** — `POST /caption/folder`
  (JSON body), `POST /caption/manifest`, and `POST /caption/manifest/stream`
  (form field) can now also write an `<image>.xmp` sidecar next to each source
  image via `XmpSink` (`dc:subject` = raw tag keywords, `dc:description` =
  final caption). XMP sidecars are the zero-coupling interop surface:
  Lightroom, digiKam, and Immich all ingest them natively on library scan.
  Independent of `write_sidecar` (write either or both); by default follows
  the same overwrite semantics as the `.txt` sidecars (pre-existing files on
  disk are replaced; duplicate targets within one batch — under any path
  spelling — are per-image collision errors), and `xmp_overwrite: false`
  instead turns a pre-existing `.xmp` (e.g. one Lightroom/digiKam already
  populated — XMP writes never merge) into a per-image error. Responses gain
  an additive `xmp_written` count, and successful
  results/progress lines an `xmp_path`. On `POST /immich/caption/stream`,
  `write_xmp: true` is rejected with 400 — Immich assets are captioned in
  memory with no local path; pull the album first (`/immich/pull`) and caption
  the folder, or use `write_back`.
- **`XmpSink.sidecar_path`** — public helper returning the `<image>.xmp`
  sidecar path for an `AssetRef` (used by the server endpoints).
- **Immich connector album support** — `ImmichSource.list_albums`,
  `ImmichSource.list_album_assets`, and `ImmichSource.fetch_original` (raw
  bytes download backing both the pull endpoint and `fetch_image`). Connector
  instances now reuse one pooled `httpx.Client` per instance (`close()`
  releases it) instead of a fresh TCP+TLS handshake per request — the
  per-asset pull/write-back loops make that per-call cost hot.

## [0.3.0] - 2026-07-01

Backwards compatible with `0.2.0` — no breaking API or default-behavior changes.
The public API (`ArgusLens`, `CaptionResult`, `CaptionTargetProfile`,
`CategoryConfig`, `TokenBudgetConfig`, the `CaptionBackend` protocol), export
schemas, and runtime dependencies are unchanged. All new capabilities are
additive/opt-in and are not wired into the default captioning path.

### Added
- **`openai-compat` backend** — caption via any server speaking the OpenAI
  `/chat/completions` wire format (Ollama, vLLM, LM Studio, LocalAI, llama.cpp,
  or a hosted proxy). The endpoint is fully configurable (`base_url`) and the
  API key is optional, since local servers typically need no credentials.
  Config resolves from constructor args → `ARGUS_OPENAI_COMPAT_{BASE_URL,MODEL,API_KEY}`
  env vars → defaults (Ollama localhost + `llava`). Uses only the core `httpx`
  dependency, so no new install extra is required. Adds a `--base-url` option to
  `argus-lens caption`. (#25)
- **Connectors I/O layer** — `Source`/`Sink` protocols with `FilesystemSource`
  and `XmpSink`, plus an **Immich source + sink** for pulling/pushing assets and
  writing caption sidecars. `ImmichSource.list_assets` pages through the Immich
  search API (with `since` for incremental sync) and `ImmichSink.write` pushes
  keywords (tag upsert + assign) and descriptions back to Immich, making the
  companion-service loop usable end to end. (#17, #18, #29)
- **Structured backend output** — new `BackendOutput` / `Tag` types so backends
  can emit structured tags with scores instead of bare strings. (#12)
- **Per-tag provenance** — provenance metadata built from `BackendOutput`,
  including an `included` flag marking which tags passed the threshold. (#13)
- **Taxonomy normalization** — controlled-vocabulary normalization layer to
  canonicalize tag labels. (#16)
- **Pluggable assembly profiles** — `AssemblyProfile` protocol + registry with
  registration validation, enabling intent-specific assembly behavior. (#15)
- **RAM++ backend** — scaffold for a photo-domain tagging backend (reported as
  unavailable until its dependencies/model are wired). (#14)

### Changed
- **Device placement via the `load(device)` contract** — the engine's configured
  `device` flows to backends through `load(device)`, which each backend records
  and applies to its (lazy) model loads; `caption_image` is device-free on the
  canonical path. The engine calls `load()` exactly once, lazily, and the
  check-and-set is thread-safe for engines shared across request threads. The
  torch backends (`florence2`, `blip2`) retain an **optional** `device` override
  on `caption_image` for backwards compatibility with pre-0.3 direct callers.
  Replaces the interim `caption_image` signature-sniffing introduced during
  development. (#10, #20, #21, #22)
  - Fixes an explicitly-set engine device being dropped for hybrid prose
    backends, and lets `wd14` be pinned to CPU; `wd14` selects ONNX Runtime
    providers without requiring torch (so `[wd14-gpu]` still uses CUDA) and keys
    its session cache by device intent plus the configured model directory, so
    backends pointing at different models never share a cached session.
- **CUDA OOM retry** — backend inference retries on CUDA out-of-memory with cache
  cleanup; the wait budget is configurable and observable via the new keyword-only
  `ArgusLens(oom_retry_max_wait_s=..., oom_retry_interval_s=...)` parameters
  (default 180s / 5s; set max wait to `0` to fail fast). (#9)
- `BackendOutput.raw` typed as `dict[str, Any]`. (#12)

### Fixed
- **`wd14` tagger repaired and bumped to `wd-vit-tagger-v3`** — fixes the dead
  download path and corrects tag handling: ratings are excluded by tag *category*
  (not a fragile `rating:` name prefix), preprocessing matches SmilingWolf v3
  (white square-pad → BICUBIC → BGR), and the input size is read from the model.
  Guards against a model/`selected_tags.csv` size mismatch instead of silently
  truncating. The cache key stays import-light (no `onnxruntime` import on the
  caption path). (#23, #24)
- **Connectors robustness** — Immich asset IDs are URL-encoded and headers tidied;
  XMP sidecars are protected and illegal XML characters stripped. (#17, #18)
- **Taxonomy** — immutable default and blank labels dropped. (#16)
- **Server: folder captioning confined to the source root** — `POST /caption/folder`
  now resolves its `folder` inside `--source-root` / `LENS_SOURCE_PATH` (relative
  or absolute-within-root) and rejects anything else, closing an unauthenticated
  arbitrary-directory walk + sidecar-write exposure; the standalone image sets
  `LENS_SOURCE_PATH=/data`. CORS no longer combines a wildcard origin with
  credentials.
- **Server: batch loops unified and hardened** — the three batch endpoints
  (`/caption/manifest`, `/caption/manifest/stream`, `/caption/folder`) share one
  parse + caption/sidecar helper: manifest lines that aren't JSON objects are a
  400 instead of a crash, a failed sidecar write counts the row as failed only
  (no more `captioned + failed > total`), same-stem sidecar collisions
  (`cat.jpg` + `cat.png` → `cat.txt`) are reported instead of silently
  overwritten, both manifest endpoints accept `prose_enrichment`, and the
  supported-extension list is shared with the connector layer (adds
  bmp/tiff/gif).
- **Server: no event-loop blocking** — `/caption/stream` now pulls its sync
  generator via a worker thread and `/caption/folder` walks the tree off the
  event loop, so long inference (including OOM-retry waits) no longer freezes
  the server.
- **`wd14` upgrade path** — when the model file is (re-)downloaded, a leftover
  `selected_tags.csv` from a previous model version is refreshed with it, so
  0.2.0 caches no longer trip the size-mismatch guard after upgrading.
- **OpenAI backends: guarded response parsing** — `openai` and `openai-compat`
  raise a clear `RuntimeError` on empty `choices` or null content (refusals /
  content filters) instead of an opaque `AttributeError`/`IndexError`;
  `openai-compat` also joins list-form content parts.
- **Packaging/config** — the `all` extra now includes `python-multipart` (the
  server's multipart endpoints 500'd under `pip install argus-lens[all]`);
  `serve` honours `ARGUS_BACKEND`; the documented-but-unread `ARGUS_API_KEY`
  is replaced by the real per-backend key variables in compose/docs; PyPI
  metadata gains Homepage/Issues/Changelog URLs.

### Tests / CI / Docs
- Backend class-contract smoke tests, including a variant that runs without
  optional dependencies installed. (#19)
- Wire-format tests for the `openai-compat` backend via `httpx.MockTransport`. (#25)
- Device-contract tests: `wd14` provider selection + provider-keyed cache, the
  back-compat `device` override, `resolve_device` behavior, and a single
  `load()` under concurrent first use. (#22)
- `wd14` v3 tests: rating-category exclusion + threshold filtering and the
  square-pad/BGR preprocessing, run against a fake ONNX session. (#23, #24)
- Expanded RAM++ backend tests.
- CI: pinned `ruff==0.15.16` for reproducible lint; resolved ruff findings and
  reformatted the codebase.
- Docs: documented the `openai-compat` backend in the README and `.env.example`;
  linked `awesome-immich` in the README.

## [0.2.0] - 2026-05-29

### Added
- OpenAI-compatible `/v1` server endpoint for Frigate GenAI integration.

### Docs
- Added value proposition, comparison table, and intent-aware positioning.
- Added a prominent link to the `argus-vision-demo` web UI.

## [0.1.0] - 2026-04-17

### Added
- Initial release: structured, intent-aware image captioning pipeline for LoRA
  training and dataset curation. Local backends (WD14, Florence-2, BLIP-2) and
  cloud backends (OpenAI, HuggingFace Inference, Replicate, NVIDIA NIM), hybrid
  tag+prose pipelines, the category-bucketed assembly engine, CLI, FastAPI
  server, and `.txt`/JSON/JSONL/CSV exporters.

[Unreleased]: https://github.com/smk762/argus-lens/compare/v0.20.1...HEAD
[0.20.1]: https://github.com/smk762/argus-lens/compare/v0.20.0...v0.20.1
[0.20.0]: https://github.com/smk762/argus-lens/compare/v0.19.1...v0.20.0
[0.19.1]: https://github.com/smk762/argus-lens/compare/v0.19.0...v0.19.1
[0.19.0]: https://github.com/smk762/argus-lens/compare/v0.18.0...v0.19.0
[0.18.0]: https://github.com/smk762/argus-lens/compare/v0.17.0...v0.18.0
[0.17.0]: https://github.com/smk762/argus-lens/compare/v0.16.0...v0.17.0
[0.16.0]: https://github.com/smk762/argus-lens/compare/v0.15.0...v0.16.0
[0.15.0]: https://github.com/smk762/argus-lens/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/smk762/argus-lens/compare/v0.13.0...v0.14.0
[0.13.0]: https://github.com/smk762/argus-lens/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/smk762/argus-lens/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/smk762/argus-lens/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/smk762/argus-lens/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/smk762/argus-lens/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/smk762/argus-lens/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/smk762/argus-lens/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/smk762/argus-lens/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/smk762/argus-lens/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/smk762/argus-lens/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/smk762/argus-lens/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/smk762/argus-lens/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/smk762/argus-lens/releases/tag/v0.1.0
