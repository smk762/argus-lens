---
status: accepted
date: 2026-12-13
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [gpu, backends, refine, reconcile]
---

# 0023. Fail a remote call whose granted host does not resolve

## Context and problem

[ADR 0017](0017-lease-remote-ollama-models-from-argus-iris.md) hands a grant back when it names a globally routable
host, and the call then runs unleased at its configured URL, so a public address registered with iris never receives
a prompt or image. `is_self_hosted` also answered False for a host name that resolves to no addresses, so a grant lens
could not resolve was treated as a public one (#260). That is the common case of a LAN name (`http://node-a:11434`)
registered with iris and called from a container that doesn't use the LAN's DNS. Every prose, refine and verify call
then ran unleased, with a warning that blamed a public address, while iris believed the GPU free.

## Decision drivers

- Nothing should run unleased on a GPU iris is placing other tenants on, unless an operator can see why.
- "Does not resolve" is a misconfiguration to fix, not a privacy guard to apply.

## Considered options

1. **Fail the call.** Chosen.
2. **Run unleased at the configured URL, under its own event.** Rejected: captions keep flowing, but iris
   double-books the GPU for as long as the misconfiguration lasts, and a warning is easy to miss.

## Decision

- A grant whose host has no addresses (`remote_gpu._host_class` answers `unresolvable`) is told apart from one that
  resolves to a public address. It is handed back, logged as `remote_lease_grant_unresolvable` (never
  `remote_lease_grant_not_self_hosted`), and the call raises `GrantHostUnresolvable`, which names the host. Nothing
  is sent, either to the granted URL or unleased to the configured one.
- A grant that names nothing to call (`http:///v1`, `ftp://node:11434`) is treated the same: handed back, logged as
  `remote_lease_grant_unresolvable` and raised as `GrantHostUnresolvable`. Added on 2026-12-24: 0.20.0 ran that call
  unleased at its configured URL, which is option 2 below another name. A grant with only its scheme missing
  (`node:11434`) is read as `http://node:11434` and is not one of these.
- `GrantHostUnresolvable` is a `ConnectionError`, so each caller treats it as it treats an unreachable grant
  ([ADR 0022](0022-keep-the-iris-services-snapshot-when-a-lease-or-grant-fails.md)): prose fails that caption;
  `Refiner.refine` keeps the deterministic captions and starts the unavailable cooldown; verify logs
  `reconcile_verify_failed` and leaves the prose.
- Operators register each `ollama` service with iris by IP, or by a name lens's resolver knows
  (`docs/gpu-sharing.md`).
- Checked by `test_remote_leases::test_a_grant_whose_host_does_not_resolve_fails_the_call`,
  `test_remote_leases::test_a_grant_that_names_no_host_fails_the_call` and `test_adr_0023`.

## Consequences

- Good: a misregistered Ollama is loud at the first call, and iris's accounting is never wrong because of it.
- Bad: captions that use a remote prose model fail until the registration or DNS is fixed, even where the configured
  URL is up and an unleased call would have worked.
- A transient resolver failure also fails that call. Failed lookups are not cached (`_resolve`), so the next call
  asks again.

## When to revisit

If transient DNS failures make this a common caption failure: then retry the lookup, or fall back as option 2.

## Sources

- #260; ADR 0017 and 0022.
