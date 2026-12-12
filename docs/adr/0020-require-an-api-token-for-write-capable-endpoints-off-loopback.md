---
status: accepted
date: 2026-12-12
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [security, server]
---

# 0020. Require an API token (`ARGUS_LENS_API_TOKEN`) for write-capable endpoints, on every bind address

## Context and problem

[ADR 0009](0009-fence-the-unauthenticated-server-at-the-source-root-and-the-network.md) fenced each input of an
unauthenticated server and recorded its cost: "on a trusted network the endpoints remain open to any caller that
sends no `Origin`". It also says: "Adding authentication to the caption endpoints is not recorded as considered."

Every endpoint except `/admin/unload` was unauthenticated, and the caption endpoints (caption, folder, manifest,
URL fetch, Immich, `/v1`) write sidecars into the source root and run the GPU. Both Docker images run
`serve --host 0.0.0.0`. `docker-compose.yaml` publishes the port on `127.0.0.1` only, but any other port mapping or
network change gave unauthenticated write access, and the only safeguard was the README's advice to expose lens
only on a trusted network (#238).

This ADR replaces that consequence of ADR 0009 and its premise that the server is unauthenticated. The fences of
0009 stand: a caller with the token is still held to the source root, the URL fence, `WriteGuard` and read-only
mode.

## Decision drivers

- ai-code-auditor pack `a8cd551d5d` (HIGH): unauthenticated write-capable endpoints on a `0.0.0.0` listener.
- A plain `argus-lens serve` on its `127.0.0.1` default is how lens is run by hand and by a local UI. Keeping
  that open with no setup was this ADR's first design; it leaves a loopback lens behind a same-host proxy or
  tunnel open to every caller of the proxy, the gap ADR 0019 closed for `/admin/unload`.
- argus-iris reads `GET /health` and evicts through `/admin/unload` with the admin token; neither may start
  needing a second token.
- Frigate's OpenAI provider can send one bearer token (`api_key`) and nothing else.

## Considered options

The three options are those of #238.

1. **An optional token that gates the endpoints when set, with a start-up warning off loopback.** Rejected: an
   unconfigured network-reachable server stays open, which is the case the pack reports.
2. **Require a token whenever the server isn't bound to loopback.** The first design, proposed on 2026-12-09 and
   not accepted: the bind address is a weak signal for "this caller is on this machine" (ADR 0019).
3. **Accept the risk under ADR 0009 and record why.** Rejected.
4. **Always require the token, on every bind address.** Chosen when this ADR was accepted (2026-12-12).

#238 also offered "or refuse to start in the container without one". Not taken: a lens that starts
still answers `/health` and `/admin/unload`, so argus-iris keeps seeing the tenant, and the `503` names the
variable to set.

## Decision

- **The mechanism comes from argus-cortex** ([cortex ADR-0012](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0012-services-bind-loopback-by-default-write-routes-need-a-service-token-off-loopback.md), released in
  argus-cortex 0.20.0, which lifted this ADR's first design into cortex). Lens keeps no copy of it: the app-wide
  dependency is `argus_cortex.server.api_token`, `/health` reports `server.api_token_required`. Lens decides only what is its own: the variable, the exempt
  route, and that `serve` never runs open. That is stricter than cortex ADR-0012, which lets a loopback-bound
  service run without the token.
- **The variable** is the suite-wide `ARGUS_LENS_API_TOKEN` (`peers.peer_token_env("lens")`), declared as a cortex
  `Setting` with `LENS_API_TOKEN`, the name this ADR first chose, as an alias: it is still read, with a
  deprecation warning once, and when both are set the suite-wide name wins. One suite-file line then configures
  lens and every caller that reads the token with `peers.peer_token`.
- Every route that is not a read (any method but `GET`, `HEAD`, `OPTIONS`) requires
  `Authorization: Bearer $ARGUS_LENS_API_TOKEN`. Today that is every `POST`:
  `/caption`, `/caption/url`, `/caption/batch`, `/caption/stream`, `/caption/manifest[/stream]`, `/caption/folder`,
  `/immich/pull`, `/immich/caption/stream` and `/v1/chat/completions`. A missing or wrong token is a `401`.
- With the variable unset those routes answer `503` on every server, loopback-bound ones included.
  `argus-lens serve` passes nothing about its bind address, and prints a warning when it starts without a token.
- `create_app(open_without_token=True)` remains for an embedder that authenticates in front of the app, and for
  tests. It is an argument in code, not a setting: no environment variable, flag or bind address turns it on.
  `create_app` defaults to closed.
- With the variable set the token is required whatever `open_without_token` says.
- The check is one app-wide dependency, not a decorator on each route: a route added later is covered without
  being named. `/admin/unload` is exempted by its route template (`exempt_paths`), never by the request path.
- `/admin/unload` keeps its own token (`ARGUS_ADMIN_TOKEN`, [ADR 0019](0019-always-require-the-admin-token-for-admin-unload.md))
  and does not take the API token. Reads stay open: `/health`, `/profiles`, `/backends`, `/folders`,
  `/immich/albums`, `/v1/models`.
- `/health` gains `api_token_required` (additive), so a UI can ask for the token before a refused request.
- Checked by `test_api_token` (`::test_every_write_route_is_closed_without_a_token`,
  `::test_every_write_route_needs_the_token_once_it_is_set`,
  `::test_serve_closes_the_caption_endpoints_without_a_token_on_every_bind_address`,
  `::test_the_old_name_lens_api_token_still_works`).

## Consequences

- Good: an unconfigured lens that the network can reach no longer captions, fetches URLs or writes sidecars for
  anyone.
- Bad: every caller of lens breaks until it sends the token: argus-curator, argus-iris (for any
  call but `/health` and `/admin/unload`), argus-lightbox's bake, the studios and Frigate (`api_key`). Each needs a change or a
  setting in its own repo; this is a suite-wide change.
- Bad: every deployment needs `ARGUS_LENS_API_TOKEN`, Docker or not, and so does local use: a plain
  `argus-lens serve` on `127.0.0.1` answers `503` to every `POST` until the variable is set, and a local UI must
  hold the token.
- Good: no proxy, tunnel or bind address reopens the write routes without the token.
- Bad: the reads that stay open disclose folder names under the source root (`/folders`) and Immich album names
  (`/immich/albums`) to anyone who reaches the port.
- Good: the read list, the route-template exemption and the fail-closed default are cortex's, shared with every
  service that adopts ADR-0012, and tested there; a fix there reaches lens with a cortex release.
- Neutral: lens needs `argus-cortex>=0.20.0`. A deployment that set `LENS_API_TOKEN` keeps working and logs a
  deprecation warning until it is renamed.
- Neutral: a browser UI must hold the token to write. `WriteGuard` still refuses a cross-site write whether or not
  it carries one.

## When to revisit

When cortex ADR-0012 is superseded (for example by per-caller credentials), or if the token on loopback proves
too costly for local use (then: an explicit opt-in, weighed against ADR 0019's reasoning); drop the `LENS_API_TOKEN` alias once no deployment or caller uses it.

## Sources

- #238; ai-code-auditor pack `a8cd551d5d`.
- [cortex ADR-0012](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0012-services-bind-loopback-by-default-write-routes-need-a-service-token-off-loopback.md)
  and argus-cortex 0.20.0 (`server.api_token`, `server.api_token_required`,
  `peers.peer_token_env`, `settings.Setting`).
- ADR 0009 "Consequences" and "Considered options"; ADR 0016 and ADR 0019 (`/admin/unload`).
- `Dockerfile`, `Dockerfile.standalone` (`--host 0.0.0.0`), `docker-compose.yaml`.
