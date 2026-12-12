---
status: accepted
date: 2026-12-05
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [gpu, backends, refine, reconcile]
---

# 0017. Lease the remote Ollama models lens calls from argus-iris

## Context and problem

The suite rule is that every Argus GPU job goes through argus-iris, unless the job is a call to a third-party cloud
API. Lens leased only the models it runs in-process (kinds `caption` and `caption-batch`). Its `openai-compat`
prose backend, the refiner and the `openai_compat` verifier called `/v1/chat/completions` on a configured URL with no
lease, though that URL is usually an Ollama running the model on a GPU. iris could not queue that work, make room for
it, place it on a node that has the model, or notice an Ollama with no GPU. A lightbox tape run captioned 205 photos
on a CPU Ollama for about 4.5 hours, and nothing flagged it (#200, smk762/argus-lightbox#68). The interim fix (#209)
logs a warning; this decision makes the calls lease.

This decision keeps one exception to the suite rule, by choice: while iris is unreachable, a call to an Ollama iris
serves runs unleased (see Decision and Consequences). Without it, an iris outage would stop every caption that uses a
remote model.

## Decision drivers

- #200, and argus-darkroom's `expand` kind, which already leases `ollama:<model>` per call and calls the grant's
  `base_url`.
- [ADR 0008](0008-reconcile-after-the-captions-gpu-lease-is-released.md): a lease is never taken inside another, and
  the flock fallback would deadlock against itself if one were.
- A deployment whose Ollama iris doesn't serve must keep captioning. A lease iris refuses must not become a failed
  caption that worked yesterday.

## Considered options

1. **Lease each remote call on `ollama:<model>` when the broker is the coordinator and iris serves the URL.** Chosen.
2. **Lease every self-hosted URL whenever a broker is configured.** Rejected: an Ollama iris doesn't serve would be
   refused, or sent to another Ollama the operator didn't choose, and captions that worked would start failing.
3. **Keep the warning only.** Rejected: iris still can't queue, place or make room for the work.

## Decision

- New kinds in `gpu-tenant.yaml`, `prose`, `refine` and `verify`, each on an `ollama:` target. The figures are in
  `remote_gpu.REMOTE_FOOTPRINTS`, and `test_gpu_tenant` keeps the two in step. Each call leases
  `ollama:<configured model>` at the caption's priority: `interactive` for one image, `batch` for `caption-batch`.
- A call is leased only when all of these hold:
  - the coordinator is the broker;
  - the URL is self-hosted: its host is not globally routable, or has a local name;
  - one of iris's live `ollama` services (`GET /services`, cached for five minutes) has the URL's host and port.
  Otherwise the call runs unleased at its configured URL, as before, and the #209 warning names an unserved
  self-hosted URL.
- That five-minute snapshot is the whole served-URL check (`IrisServices`, `ttl_s` 300s). A failed `GET /services`
  does not start another five minutes: it keeps the last good snapshot and retries after 15 seconds (`retry_s`).
  Inside the window an Ollama that has gone down is still treated as served, so the call is leased and the grant may
  name it; an Ollama registered since the last good read is treated as unserved for up to five minutes, so its URL
  runs unleased at the configured URL. The snapshot is not dropped when a lease fails or a granted `base_url` cannot
  be reached. Invalidating the cache on a lease or connection failure was considered and not taken: a refused
  connection is about the host iris placed, not about whether the configured URL is still in `/services`. Dropping
  the snapshot would make the next call lease again (iris may grant the same host) or, once a refresh shows the
  configured URL gone, run unleased at that URL. That does not save this caption, and it would hide a URL iris still
  serves if the failure was a blip. A lease that fails because iris itself is unreachable is the exception below.
- A call whose grant names an unreachable host is not sent to the configured URL instead, and the failure does not
  drop the `/services` snapshot. The lease is released as the call returns or raises. Prose
  (`OpenAICompatBackend.caption_image`) lets the transport error out, so that caption fails — including where the
  configured URL is still up and an unleased call would have run. Refine (`Refiner.refine`) catches it, keeps the
  deterministic captions, and a connection failure starts the unavailable cooldown (default 60s) so later images
  skip the endpoint. Verify (`Reconciler.reconcile`) logs `reconcile_verify_failed`, counts the error and leaves the
  prose; the caption does not fail. A folder walk and an Immich album record that image's error and continue;
  `/caption/batch` does not catch it, so one dead grant aborts the batch.
- The grant's `base_url` (an Ollama root) is where the call goes, with the configured URL's path (`/v1`) kept. cortex's
  `RemoteBackend` drops credential headers on another origin.
- Remote leases go through a copy of the broker client with no fallback. While iris is unreachable a remote call runs
  unleased. The host-local `flock` would wait for free VRAM on a GPU the model doesn't use.
- Leases never nest. The engine sets the remote lease (a context variable) only outside its in-process lease. A
  hybrid whose prose stage is remote (`remote_model = True`) leases its tag stage alone, then runs prose under its
  own lease. Reconciling and refining already run after the caption's lease.

## Consequences

- Good: iris sees, queues and places lens's Ollama work, and spreads it over the Ollamas that serve the model.
- Good: nothing changes for a deployment without a broker, a cloud URL, or an Ollama iris doesn't serve.
- Bad: with iris placing calls, a caption's prose may come from a different Ollama than the one configured (same
  model name). That is the point, but it is a change.
- Bad: a hybrid with remote prose now releases the GPU between its tag and prose stages, so another tenant can take
  it in between. The tag model stays resident, so only the lock is lost.
- Bad: the kinds' figures are for the usual models. A larger model is caught by iris's learned p95 only after a few
  leases.
- Bad: an exception to the every-GPU-job-through-iris rule. While iris is unreachable (the broker refuses the
  connection, times out or answers 5xx), a call to an Ollama iris serves runs unleased: no queueing, no VRAM
  accounting and no placement, while other tenants that reach iris may be granted the same GPU. The Ollama can then
  load the model over VRAM another tenant's lease holds, so one of them fails or is slowed. It applies only to URLs
  iris served at its last good `GET /services` read, only while the broker can't be reached, and each call asks the
  broker again, so leasing resumes with the first call after iris is back. Failing or deferring the call instead was
  rejected: it would turn an iris outage into failed captions on a deployment whose GPU may well be idle.
- Bad: the served-URL check can be five minutes stale, in both directions. An Ollama that has gone down is still
  treated as served, so leases and grants can point at it; if that granted `base_url` is unreachable the prose
  caption fails instead of falling back to the configured URL, which may still be up. A newly registered Ollama is
  treated as unserved for up to five minutes (no queue, no placement), and the #209 warning can name a URL iris has
  since registered. The cache is not invalidated on that failure (see Decision).

## When to revisit

If iris's grant starts carrying the full OpenAI-compatible URL, or cortex grows a "does iris serve this URL" call
that replaces the `/services` match, or a dead grant becomes a common caption failure — then invalidate the
`/services` snapshot on connection failure, or retry the configured URL.

## Sources

- #200, #209 (the interim warning); smk762/argus-lightbox#68.
- argus-darkroom `gpu.py` / `engine.py` (`expand`), argus-iris `GET /services`, cortex `gpu_wire.LeaseStatus.base_url`,
  `RemoteBackend.post_json(base_url=)`.
