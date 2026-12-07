---
status: accepted
date: 2026-12-07
deciders: [smk762]
supersedes: [16, 18]
superseded-by: []
tags: [security, server, gpu]
---

# 0019. Always require `ARGUS_ADMIN_TOKEN` for `/admin/unload`, on every bind address

## Context and problem

[ADR 0016](0016-close-admin-unload-without-a-token-unless-bound-to-loopback.md) left `/admin/unload` open without
`ARGUS_ADMIN_TOKEN` on a server bound to loopback. [ADR 0018](0018-close-admin-unload-to-proxied-requests-without-a-token.md)
narrowed that to requests carrying no proxy forwarding header (`Forwarded`, `X-Forwarded-For`, `X-Forwarded-Host`,
`X-Real-IP`). It assumed that "common proxies (Caddy, nginx, Traefik) add `X-Forwarded-For` or `Forwarded` by
default".

nginx's default `proxy_pass` adds neither `X-Forwarded-For` nor `X-Real-IP` unless the operator sets them with
`proxy_set_header`, and a tunnel can forward with no header at all. Behind either, every remote caller of a
loopback-bound lens reached the open route and could unload the models without a token. Nothing in the request
reliably tells a caller behind a same-host proxy from a local one.

## Decision drivers

- ai-code-auditor pack `342b09dbd4` (HIGH, 2026-12-07): the ADR 0018 check fails open when the proxy adds no
  forwarding header, which is nginx's default.
- A header's presence, and the bind address, are both weak signals for "this caller is on this machine".

## Considered options

1. **Always require the token.** Chosen: it doesn't depend on how a proxy is configured.
2. **Make the loopback exemption an explicit opt-in** (an environment variable for local development). Rejected:
   an opt-in that reopens the route has the same gap whenever it is left on behind a proxy.
3. **Keep ADR 0018 and only correct its docs.** Rejected: the fail-open case is a default nginx setup, not an edge
   case.

## Decision

- `create_app` builds `/admin/unload` on one closed `argus_cortex.auth.bearer(ARGUS_ADMIN_TOKEN)` check. With the
  variable unset it is a `503` whatever the bind address or the caller. A missing or wrong token is a `401`.
- `create_app` loses its `admin_open_without_token` argument, and `server` loses `is_loopback_host` and
  `_PROXY_HEADERS`. `serve` passes nothing about its bind address.
- Checked by `test_meta_endpoints::test_admin_unload_is_closed_without_a_token_from_any_caller` and
  `test_cli_io::test_serve_closes_admin_unload_without_a_token_on_every_bind_address`.

## Consequences

- Good: no proxy, tunnel or header setup can reopen the route without the token.
- Bad: local development that calls `/admin/unload` (by hand, or a local argus-iris) must set `ARGUS_ADMIN_TOKEN`,
  which iris already shares through the suite file.

## When to revisit

If cortex's `bearer` grows a suite-wide policy for unset tokens.

## Sources

- ADR 0016 and ADR 0018 "Consequences"; pack `342b09dbd4`.
