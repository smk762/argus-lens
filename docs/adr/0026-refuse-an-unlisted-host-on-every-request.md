---
status: proposed
date: 2026-12-31
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [security, server, dns-rebinding]
---

# 0026. Refuse an unlisted Host on every request, and trust lens's own service names

## Context and problem

Lens's write guard checks `POST`, `PUT`, `PATCH` and `DELETE` only, and its reads need no token (ADR 0020). A page
loaded from a DNS name rebound to lens's address is same-origin with it, so it could read `/folders`, `/backends` and
`/immich/albums`. A request with `Host: evil.example` got all of them that don't need Immich configured.

argus-cortex has `HostGuard` for this (its ADR-0016). On its own it accepts an IP address, `localhost` and listed names.
The suite's compose files reach lens by name: argus-studio at `argus-lens:8100`, argus-lightbox and argus-halo at
`lens:8100`. None of them lists those names.

## Decision drivers

- Reads need the same protection as writes (argus-cortex ADR-0016).
- The suite's compose deployments must keep working when they raise lens's image.

## Considered options

1. **`HostGuard`, trusting `ARGUS_LENS_TRUSTED_HOSTS` plus `lens` and `argus-lens`.** Chosen; argus-puppet does the same
   (its ADR-0014).
2. **`HostGuard` with the listed names only.** Rejected: studio, lightbox and halo's curator would get `403` until each
   was configured.
3. **Leave `/health` open to any `Host` with cortex's `open_paths`.** Rejected: `/health` names the source folder, and it
   needs a newer cortex than lens uses. A monitor that uses another name lists it.

## Decision

`create_app` adds `HostGuard` with the configured trusted hosts and `OWN_HOSTS`. The two built-in names are trusted for
the `Host` check only, not by `cross_site_refuse`.

## Consequences

- Good: a rebound public name reads nothing. A single-label name has no public DNS record to rebind.
- Bad: a caller that uses another name (a machine name, a proxy's name, `host.docker.internal`, a generated container
  name) gets `403` until it is listed. The release note says so.
- Bad: a local resolver can answer for `lens` or `argus-lens`, and both are trusted outside a container network too.

## When to revisit

When cortex's `HostGuard` learns a service's own peer name by itself.

## Sources

- argus-cortex#447; argus-cortex ADR-0016; argus-puppet ADR-0014.
- argus-studio `compose.yaml`, argus-lightbox `compose.yaml`, argus-halo `modules/demo/cloud-init.yaml.tftpl`.
