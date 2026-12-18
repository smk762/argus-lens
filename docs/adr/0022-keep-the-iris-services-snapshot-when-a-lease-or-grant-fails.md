---
status: accepted
date: 2026-12-12
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [gpu, backends, refine, reconcile]
---

# 0022. Keep the iris `/services` snapshot when a lease or a granted host fails, and never redirect a dead grant

## Context and problem

[ADR 0017](0017-lease-remote-ollama-models-from-argus-iris.md) leases a remote model call when one of iris's live
`ollama` services has the configured URL's host and port, and reads that list from `GET /services`, cached for five
minutes. It also lets a call run unleased while iris is unreachable. It did not say what the cache costs, what happens
when a grant names a host that cannot be reached, or what the unleased exception costs other tenants. Two audit
findings asked (packs fixed in #232 and #236), and the answers are decisions, so they are recorded here and not edited
into ADR 0017.

## Decision drivers

- A caption could fail where an unleased call would have run, and no record said that was chosen.
- A refused connection says something about the host iris placed. It says nothing about whether the configured URL
  is still one iris serves.
- An iris outage should not stop every caption that uses a remote model.

## Considered options

1. **Keep the snapshot and let the call fail.** Chosen.
2. **Invalidate the `/services` snapshot on a lease or connection failure.** Rejected: the next call would lease again
   (iris may grant the same host) or, once a refresh shows the configured URL gone, run unleased at that URL. That
   does not save this caption, and it would hide a URL iris still serves if the failure was a blip.
3. **Retry a dead grant at the configured URL.** Rejected for now: it runs a call unleased on a GPU iris is placing
   other tenants on, to cover a failure iris should hear about.
4. **Fail or defer remote calls while iris is unreachable.** Rejected: it would turn an iris outage into failed
   captions on a deployment whose GPU may well be idle.

## Decision

- The five-minute snapshot is the whole served-URL check (`IrisServices`, `ttl_s` 300s). A failed `GET /services`
  does not start another five minutes: it keeps the last good snapshot and retries after 15 seconds (`retry_s`).
  Inside the window an Ollama that has gone down is still treated as served, so the call is leased and the grant may
  name it; an Ollama registered since the last good read is treated as unserved for up to five minutes, so its URL
  runs unleased at the configured URL. The snapshot is not dropped when a lease fails or a granted `base_url` cannot
  be reached. Invalidating the cache on a lease or connection failure was considered and not taken (option 2). A lease
  that fails because iris itself is unreachable is the exception ADR 0017 already makes.
- A call whose grant names an unreachable host is not sent to the configured URL instead, and the failure does not
  drop the `/services` snapshot. The lease is released as the call returns or raises. Prose
  (`OpenAICompatBackend.caption_image`) lets the transport error out, so that caption fails, including where the
  configured URL is still up and an unleased call would have run. Refine (`Refiner.refine`) catches it, keeps the
  deterministic captions, and a connection failure starts the unavailable cooldown (default 60s) so later images
  skip the endpoint. Verify (`Reconciler.reconcile`) logs `reconcile_verify_failed`, counts the error and leaves the
  prose; the caption does not fail. A folder walk and an Immich album record that image's error and continue;
  `/caption/batch` does not catch it, so one dead grant aborts the batch. Captions already produced in that
  request are discarded: the handler returns them only after every image has been captioned.
- ADR 0017's unleased call while iris is unreachable stays, as a chosen exception to the suite rule that every GPU
  job goes through iris. Each such call logs a warning (`test_remote_leases`).
- Checked by `test_adr_0022::test_adr_0022_documents_services_cache_staleness_and_unreachable_grant`, which holds this
  record to the behaviour above.

## Consequences

- Good: a blip does not hide a URL iris still serves, and an iris outage does not stop captions.
- Bad: an exception to the every-GPU-job-through-iris rule. While iris is unreachable (the broker refuses the
  connection, times out or answers 5xx), a call to an Ollama iris serves runs unleased: no queueing, no VRAM
  accounting and no placement, while other tenants that reach iris may be granted the same GPU. The Ollama can then
  load the model over VRAM another tenant's lease holds, so one of them fails or is slowed. It applies only to URLs
  iris served at its last good `GET /services` read, only while the broker can't be reached, and each call asks the
  broker again, so leasing resumes with the first call after iris is back.
- Bad: the served-URL check can be five minutes stale, in both directions. An Ollama that has gone down is still
  treated as served, so leases and grants can point at it; if that granted `base_url` is unreachable the prose
  caption fails instead of falling back to the configured URL, which may still be up. A newly registered Ollama is
  treated as unserved for up to five minutes (no queue, no placement), and the #209 warning can name a URL iris has
  since registered.

## When to revisit

If a dead grant becomes a common caption failure: then invalidate the `/services` snapshot on connection failure, or
retry the configured URL. Also when ADR 0017 is revisited.

## Sources

- ADR 0017 "Decision" and "Consequences"; #232, #236.
