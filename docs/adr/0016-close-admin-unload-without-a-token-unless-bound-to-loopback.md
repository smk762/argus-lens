---
status: superseded
date: 2026-12-04
deciders: [smk762]
supersedes: []
superseded-by: [18, 19]
tags: [security, server, gpu]
---

# 0016. Close `/admin/unload` without a token unless the server is bound to loopback

## Context and problem

[ADR 0009](0009-fence-the-unauthenticated-server-at-the-source-root-and-the-network.md) let `/admin/unload` take a
bearer `ARGUS_ADMIN_TOKEN` "when one is set" (#42), so with the variable unset the route was open. Both Docker images
run `argus-lens serve --host 0.0.0.0`, and `docker-compose.yaml` passes `ARGUS_ADMIN_TOKEN=${ARGUS_ADMIN_TOKEN:-}`,
empty by default. An unconfigured deployment therefore let anyone on the network unload every resident model, a
cheap denial of service against the GPU tenant. A caller that sends no `Origin` passes `WriteGuard`, so a browser
fence does not help (ADR 0009, "Bad").

This ADR replaces the `/admin/unload` line of ADR 0009's decision; the rest of 0009 stands.

## Decision drivers

- ai-code-auditor packs `bd08aac234`, `142c0d9fe0` and `681f448bf6` (2026-12-04): the open default on a `0.0.0.0`
  listener, and a test that locked it in.
- `gpu-tenant.yaml` routes argus-iris's eviction through `/admin/unload` with `admin_auth: true`, so iris already
  sends the suite's admin token; a deployment that iris manages has one to set.
- Local development (`serve` on its `127.0.0.1` default) should not need a token to unload.

## Considered options

1. **Closed without a token, unless bound to loopback.** Chosen: only a server nothing off the machine can reach
   stays open.
2. **Always closed without a token.** Rejected: local development would need a token for a route only its own
   machine can reach.
3. **Keep it open, and warn in the README.** Rejected: the packs above show the unconfigured Docker default is the
   common case, and a warning does not change it.

## Decision

Unsafe, and not the current decision. A loopback bind is not proof that nothing off the machine can reach the
route: a reverse proxy, tunnel or port forwarder on the same host arrives as loopback. [ADR 0019](0019-always-require-the-admin-token-for-admin-unload.md)
requires `ARGUS_ADMIN_TOKEN` on every bind, including loopback, and supersedes this one. The text below records
the decision it replaced.

- `create_app(admin_open_without_token=False)` builds `/admin/unload` on `argus_cortex.auth.bearer` with
  `open_when_unset=admin_open_without_token`. With `ARGUS_ADMIN_TOKEN` unset the route answers `503` (cortex's
  "not configured, so this route is closed"); with it set, a missing or wrong token is a `401`, as before.
- `argus-lens serve` passes `admin_open_without_token=is_loopback_host(--host)` (`server.is_loopback_host`: `localhost`,
  `127.0.0.0/8`, `::1`). The images' `0.0.0.0` bind is therefore closed until the token is set.
- Checked by `test_meta_endpoints::test_admin_unload_is_closed_without_a_token_off_loopback` and
  `test_cli_io::test_serve_opens_admin_unload_without_a_token_only_on_loopback`.

## Consequences

- Good: an unconfigured network-reachable lens can no longer be made to drop its models by anyone.
- Bad: a Docker deployment without `ARGUS_ADMIN_TOKEN` loses iris eviction (`503`) until the token is set in the
  host's `.env`, as `gpu-tenant.yaml` already says it should be.
- Bad: a reverse proxy on the same host in front of a loopback-bound lens forwards to an open route; set the token
  there too.

## When to revisit

If argus-iris gains another way to evict lens (a broker-held lease revocation), or cortex's `bearer` grows a
suite-wide policy for unset tokens.

## Sources

- ADR 0009 "Decision" (`/admin/unload` line), #42, #126.
- ai-code-auditor packs `bd08aac234`, `142c0d9fe0`, `681f448bf6`.
- `Dockerfile`, `Dockerfile.standalone` (`--host 0.0.0.0`), `docker-compose.yaml` (`ARGUS_ADMIN_TOKEN`),
  `gpu-tenant.yaml` (`admin_auth: true`).
