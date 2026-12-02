---
status: accepted
date: 2026-11-30
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [backends, cortex, gpu]
---

# 0014. Lens's backend classes specialise cortex's, and model calls go through cortex's `RemoteBackend`

## Context and problem

Lens's caption backends are either local models (`LocalBackend`) or hosted APIs (`CloudBackend`)
(`src/argus_lens/backends/base.py`). For local ones, device placement used to be sniffed per call: `florence2` and `blip2` took `caption_image(image,
device=...)`, `wd14` ignored the device entirely, and an engine `device="cpu"` was dropped for hybrid prose backends
(#21; #22).

Later, cortex's backend contract was generalised from lens's own, yet none of lens's model calls used it: lens defined
its own `LocalBackend`, and each remote path built its own `httpx` client with its own retry and error handling, so it
would miss the transport spans planned in smk762/argus-cortex#241 (#172, "Problem"). "Two classes called
`LocalBackend` in the suite is confusing" (#172).

## Decision drivers

- Device placement belongs in `load(device)`; `caption_image(image)` should be device-free (#21).
- One backend contract in the suite (#174), consistent with
  [cortex ADR-0002](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0002-share-code-through-cortex-and-talk-over-http.md).
- `kind`'s `cloud` value is sent to clients, and cortex's enum says `remote` (#174).
- Nothing should probe for a GPU before a model loads (#174).

## Considered options

1. **Subclass cortex's `Backend` and `LocalBackend` without renaming, overriding every method.** Chosen (#174), "so
   custom backends and existing imports keep working".
2. **Keep lens's own unrelated `LocalBackend`.** #172 asked to decide between subclassing and keeping the name; #174
   chose subclassing.
3. **Signature sniffing for `device` (`ArgusLens._accepts_device`).** Called "a smell" and removed (#21; #22).

## Decision

- `CaptionBackend` subclasses `argus_cortex.backends.Backend`, and `LocalBackend` subclasses
  `argus_cortex.backends.LocalBackend`, but lens overrides every inherited method; `kind` stays lens's own
  `BackendKind` (#174; `CLAUDE.md` "Conventions the code doesn't show", Local vs cloud backends).
- A `LocalBackend` gets its device once through `load(device)`, which only records the intent; `device` is a property
  that resolves on read (#22; #174). The engine calls `load` once, lazily, before inference (#22).
- A `LocalBackend` sets `requires_gpu = True`, and the engine takes the GPU lease only for such a backend
  (`backends/base.py`; `engine.py`), under
  [cortex ADR-0004](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0004-share-the-gpu-through-one-lease-contract.md).
- A `CloudBackend` resolves its key from the constructor arg, else its `env_var`, and sets `requires_gpu = False`
  (`backends/base.py` `resolve_api_key`).
- Remote model calls hold a cortex `RemoteBackend`: the eval judge and VQA verifier (#175), the `openai-compat` and
  `nvidia-nim` backends, the refine rewriter and the RAM++ description writer (#176), and `hf-inference` through
  `post_bytes` (#177, after smk762/argus-cortex#255). Request shapes and response parsing stay in lens (#175; #176).
  The official-SDK `openai` backend is the one exception (#172; #177).

Checked by `tests/test_device_contract.py` (`test_lens_backends_are_cortex_backends`,
`test_local_backend_device_is_resolved_on_read_not_in_load`, `test_backend_kind_keeps_the_lens_values`).

## Consequences

- Good: `device="cpu"` is honoured by every local backend, hybrid prose and `wd14` included (#22).
- Good: no model call in `backends/`, `eval/`, `refine/` or `reconcile/` builds its own HTTP client (#177).
- Bad: a failed remote call raises `BackendError` instead of an `httpx` error, and an unreachable endpoint is retried
  up to three times, so a down judge or verifier takes about 1.5 s longer to fail (#175; #176). The rewriter keeps
  `attempts=1` (#176).
- Bad: `RemoteBackend`'s `timeout` is typed `float` with no connect timeout; the rewriter passes an `httpx.Timeout`
  with a `type: ignore` (#176, "A wart worth a cortex follow-up").

## When to revisit

Not recorded.

## Sources

- #21 and #22 (the `load(device)` contract, removal of signature sniffing).
- #172 (move onto cortex's backends); #174 (base classes); #175, #176, #177 (the `RemoteBackend` moves).
- smk762/argus-cortex#241 (transport spans), smk762/argus-cortex#255 (`post_bytes`).
- `src/argus_lens/backends/base.py`; `src/argus_lens/engine.py` (`requires_gpu` gates the lease).
- `CLAUDE.md` "Conventions the code doesn't show" (Local vs cloud backends).
