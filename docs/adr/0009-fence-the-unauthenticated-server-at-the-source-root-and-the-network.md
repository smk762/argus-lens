---
status: accepted
date: 2026-07-01
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [security, server]
---

# 0009. Fence the unauthenticated server at the source root and the network

## Context and problem

"The caption endpoints have no auth, and they write `.txt`/`.xmp` sidecars into the source root" (#75). Anyone who
reaches the port can write sidecars there (`CLAUDE.md` "Conventions the code doesn't show"). The server also reads
caller-named paths (folders, curator manifests, Immich assets) and fetches caller-supplied URLs, so each input that
names a file or a host is a way out: a crafted manifest "could read any image back through its caption, or write
`.txt`/`.xmp` sidecars into any writable directory" (#109), and `/caption/url` could make lens "GET internal-only
targets" such as cloud metadata or other suite services (#110).

## Decision drivers

- CORS never prevented writes: "A `multipart/form-data` POST needs no preflight, so any page someone visited could
  make their browser POST to `/caption/folder` on a LAN lens" (#75).
- `WriteGuard` stops only browser POSTs; "any caller that sends no Origin header (curl, scripts) gets through" (#110).
- Curator, forge and proof already used cortex's shared `WriteGuard` (#75); cortex's `net`, `limits` and `auth`
  helpers replace lens's own copies (#126,
  [cortex ADR-0003](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0003-paved-roads-for-dangerous-operations.md)).

## Considered options

For `/caption/url`, #110 listed: (1) an allow-list with an opt-in, (2) block internal addresses, resolving once and
re-checking each redirect, (3) remove the endpoint and have clients upload bytes. #111 took 2 with the allow-list of
1 (`LENS_URL_ALLOWED_HOSTS`) and an off switch (`LENS_URL_FETCH=off`). Adding authentication to the caption endpoints
is not recorded as considered.

## Decision

Each input is fenced; the rows of `CLAUDE.md` "Must never happen", "Server safety", name the test for each:

- Folder paths resolve under the source root (`05368be`); manifest rows too, symlinks included, and a manifest needs a
  source root (#109). File globs keep only files that resolve inside the folder (#153).
- `/caption/url` refuses non-global addresses unless allow-listed, connects to the checked IP, re-checks each
  redirect and refuses non-`http(s)` URLs (#111), through `argus_cortex.net.fetch` (#126). `/v1` refuses `http(s)`
  image URLs; `data:` URIs work (#109).
- `WriteGuard` refuses any cross-site write; CORS is off unless `--cors` / `--cors-origin` / `LENS_CORS_ORIGINS`, and
  `--cors-any` or `*` allows reads only, without credentials (#75). A same-host write by a bare DNS name needs
  `LENS_TRUSTED_HOSTS` (#119).
- `/admin/unload` takes a bearer `ARGUS_ADMIN_TOKEN` when one is set (#42), via cortex's `auth.bearer` (#126).
  Replaced by [ADR 0016](0016-close-admin-unload-without-a-token-unless-bound-to-loopback.md), then
  [ADR 0019](0019-always-require-the-admin-token-for-admin-unload.md): without a token it is closed on every server.
- Uploads are capped by `LENS_MAX_UPLOAD_MB` (#126). `serve` binds `127.0.0.1` by default; the Immich source drops
  the API key on a cross-origin redirect; CSV cells that start a formula are quoted (`11d8175`, #114).
- `--read-only` / `LENS_READ_ONLY` refuses every write path with a 403 before any work (#98).

## Consequences

- Good: each fence has a named test, and the README "Security" section states the boundary.
- Bad: callers broke: manifests without a source root (#109), LAN image URLs (#111), browser UIs on other origins
  (#75).
- Bad: on a trusted network the endpoints remain open to any caller that sends no `Origin` (#110).

## When to revisit

Not recorded.

## Sources

- `05368be` (folder endpoint, path-traversal guard), released in #26.
- #42 (`ARGUS_ADMIN_TOKEN`), #75 (write guard, CORS), #98 (read-only mode).
- #109 (manifest confinement, `/v1` URL refusal), #110 and #111 (`/caption/url` SSRF fence).
- #114, commit `11d8175` (loopback default, Immich redirect, CSV formula escape).
- #119 (`LENS_TRUSTED_HOSTS`), #126 (cortex `net`, `limits`, `auth`), #153 (glob containment).
- `CLAUDE.md` "Must never happen" ("Server safety") and "Conventions the code doesn't show"; `README.md` "Security".
