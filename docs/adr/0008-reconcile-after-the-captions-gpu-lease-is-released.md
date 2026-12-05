---
status: accepted
date: 2026-12-02
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [gpu, reconcile, priority]
---

# 0008. Reconcile after the caption's GPU lease is released, and give sibling calls the caption's priority

## Context and problem

Lens leases the GPU per image through cortex's coordinator
([cortex ADR-0004](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0004-share-the-gpu-through-one-lease-contract.md)),
with two kinds declared in `gpu-tenant.yaml`: `caption` (`interactive`) and `caption-batch` (`batch`, preemptible)
(#119). Reconciling calls siblings over HTTP: argus-puppet's `POST /pose`, retina OCR, an OpenAI-compatible VQA host
(#183).

Reconciling first ran inside `_infer_locked`, under lens's lease. #152 recorded the cost as a follow-up: with one GPU
job host-wide and puppet on CUDA, "puppet can't get its lease while lens holds lens's, so the call 503s until the
retries run out". The release review filed it as #183: every posture check fails after about 10 s, and "for that whole
time lens holds the lease and blocks other tenants". A sibling call also needs to say how urgent it is, so a batch
run's calls can yield to someone's single image on the sibling too (#152; `src/argus_lens/priority.py`).

## Decision drivers

- A sibling sharing the GPU through the same broker answers 503 until lens lets go (#183, #189).
- The reconciler "needs only the image, the tags and the prose, not lens's model" (#183).
- Molmo, and Florence on CUDA, run a model on lens's own GPU, so they still need a lease (#189).
- Sibling calls should carry the same class as lens's own lease kind (#152, #185).

## Considered options

1. **Run the reconciler after the caption's lease is released.** Chosen; it "also shortens lens's lease on every
   captioned image that reconciles" (#183, #189).
2. **Confirm with argus-iris that one client can hold a lease while a sibling acquires another on the same node, and
   document that.** Listed in #183; why it was not taken is not recorded.

## Decision

`ArgusLens._reconcile` (`engine.py`) runs after the caption's lease and the cold-start lock are released; the engine
stays marked busy, so `unload` and the idle reaper can't free the model mid-call (#189). A verifier that runs a model
on lens's GPU wraps each model call in `reconcile.gpu_lease.gpu_lease`, which leases from the engine's coordinator
with the caption's kind (`caption` or `caption-batch`), so `gpu-tenant.yaml` needs no new kind; it asks for the
model's footprint only while the model is cold, and holds nothing on a CPU device or outside a caption (#189). While
reconciling, `ArgusLens._reconcile` sets `argus_lens.priority.sibling_priority` from the lease kind (`interactive` for
one image, `batch` for a multi-image job), and sibling calls send it as `X-Argus-Priority`: the pose client since
#152, OCR reads since #186. A test keeps the priorities in step with `gpu-tenant.yaml`
(`tests/test_gpu_tenant.py::test_sibling_priority_matches_each_lease_kind`, #152).

## Consequences

- Good: a sibling on the same GPU can take its own lease and answer; each reconciled caption holds the lease for less
  time (#189; `docs/gpu-sharing.md`).
- Good: checked by `tests/test_reconcile_lease.py` (`CLAUDE.md` "Must never happen", the lease rows).
- Bad: argus-retina's OCR server "doesn't rank requests by the header yet, so batch reads don't actually yield there
  until it does" (#186).

## When to revisit

Not recorded.

## Sources

- #119 and #118 (lease kinds and `gpu-tenant.yaml`).
- #152 (sibling priority; the in-lease follow-up).
- #183 and #189 (reconcile outside the lease; `reconcile/gpu_lease.py`).
- #185 and #186 (`X-Argus-Priority` on OCR reads).
- `src/argus_lens/priority.py` and `src/argus_lens/reconcile/gpu_lease.py` module docstrings; `docs/gpu-sharing.md`.
- `CLAUDE.md` "Must never happen" (the lease and lease-kind rows) and "Conventions the code doesn't show".
