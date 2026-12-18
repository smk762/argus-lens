---
status: superseded
date: 2026-12-06
deciders: [smk762]
supersedes: [16]
superseded-by: [19]
tags: [security, server, gpu]
---

# 0018. Close `/admin/unload` to proxied requests without a token, even on loopback

## Context and problem

[ADR 0016](0016-close-admin-unload-without-a-token-unless-bound-to-loopback.md) leaves `/admin/unload` open without
`ARGUS_ADMIN_TOKEN` when the server is bound to loopback. It lists the gap among its consequences: "a reverse proxy on
the same host in front of a loopback-bound lens forwards to an open route; set the token there too." The protection
then depends on the operator remembering to set the token, and every remote caller of that proxy can unload the models.

This ADR replaces ADR 0016; its decision stands except for the proxied case below.

## Decision drivers

- ai-code-auditor pack `4689a1c94f` (2026-12-06): the loopback exemption is defeated by a same-host reverse proxy.
- Local development (`serve` on `127.0.0.1`, called directly) should still not need a token (ADR 0016).

## Considered options

1. **Refuse the loopback exemption to a request carrying a proxy forwarding header.** Chosen: common proxies (Caddy,
   nginx, Traefik) add `X-Forwarded-For` or `Forwarded` by default, and a direct local call carries none.
   *(Wrong for nginx: its default `proxy_pass` adds neither header. Superseded by
   [ADR 0019](0019-always-require-the-admin-token-for-admin-unload.md).)*
2. **Always require the token.** Rejected for now, as in ADR 0016: local development would need a token for a route
   only its own machine can reach.

## Decision

Unsafe, and not the current decision. A same-host proxy that adds no forwarding header (nginx's default
`proxy_pass`) still reached an open `/admin/unload`. [ADR 0019](0019-always-require-the-admin-token-for-admin-unload.md)
always requires `ARGUS_ADMIN_TOKEN` for every caller, so this header check is not what the server does.

What this ADR decided, since withdrawn:

- `create_app` builds `/admin/unload` on two `argus_cortex.auth.bearer` checks: the ADR 0016 one
  (`open_when_unset=admin_open_without_token`) for a direct call, and a closed one for a request with any of
  `Forwarded`, `X-Forwarded-For`, `X-Forwarded-Host` or `X-Real-IP` (`server._PROXY_HEADERS`). With the token set,
  both check it the same way.
- Checked, while this decision stood, by
  `test_meta_endpoints::test_admin_unload_without_a_token_is_closed_to_a_proxied_request_on_loopback`.
  The current check is ADR 0019's `test_admin_unload_is_closed_without_a_token_from_any_caller`.

## Consequences

- Withdrawn: a loopback lens behind a same-host proxy that forwards those headers was closed without the token,
  and a proxy that added none still looked like a direct local call.
- Current behaviour is ADR 0019: `/admin/unload` requires `ARGUS_ADMIN_TOKEN` for every caller, including a
  same-host proxy that adds no forwarding header.

## When to revisit

If cortex's `bearer` grows a suite-wide policy for unset tokens or proxied callers.

## Sources

- ADR 0016 "Consequences"; pack `4689a1c94f`.
