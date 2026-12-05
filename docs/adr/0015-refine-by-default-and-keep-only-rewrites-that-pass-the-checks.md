---
status: accepted
date: 2026-10-24
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [refine, captions, assembly]
---

# 0015. Refine every variant with an LLM by default, and keep a rewrite only if it passes the caption checks

## Context and problem

Deterministic assembly builds every variant from the backend's tags and prose, and a coherence post-check repairs
them (#53; `docs/refinement.md`). #53 added `argus_lens.refine`, an optional rewrite over any OpenAI-compatible chat
model, for more fluent captions. An LLM rewrite can also be wrong: it can leak identity terms into a training
caption, run over the token budget, invent content, or blank a variant (#53; #90; #112).

#72 then made refinement the default for `argus-lens serve` and `argus-lens caption`, over every variant. The PR and
its changelog entry give no reason for the default beyond what it does (#72; `CHANGELOG.md` 0.10.0).

## Decision drivers

- A rewrite is accepted only if it passes the post-check "plus identity/budget/grounding rules, with one feedback
  retry, then the deterministic fallback" (#53).
- A missing LLM must not stall captioning (`CHANGELOG.md` 0.10.0; #72).
- CLIP targets (SDXL, SD1.5) need one or two concise sentences within the CLIP budget; the rule previously said "T5
  tokens" for SDXL too (#72).
- Rewrites that passed the checks were still bad in practice: space-separated identity lists (#86, fixed by #90) and
  an empty identity reply that blanked `final_caption` (#112).

## Considered options

1. **Opt-out refinement of all variants, validated, with a deterministic fallback.** Chosen (#72).
2. **Opt-in refinement of the two training variants.** The state after #53; kept as the `Refiner` library default
   (`CHANGELOG.md` 0.10.0). Why the CLI and server default changed is not recorded.

## Decision

- `serve` and `caption` refine by default; `ARGUS_REFINE=off` or `--no-refine` opts out. `ARGUS_REFINE_VARIANTS`
  defaults to `all` (`refine/refiner.py` `refiner_from_env`; #72; `docs/refinement.md`). The test suite runs with
  `ARGUS_REFINE=off` so it never reaches a network (#72; `tests/conftest.py`).
- An unreachable endpoint fails fast (5 s connect timeout) and refinement is skipped for 60 s, recorded as
  `metadata["refine"]["skipped"] = "unavailable"` (#72; `tests/test_refine.py::test_unreachable_endpoint_is_skipped_during_cooldown`).
- `training_prose` for CLIP targets allows at most two sentences; a longer rewrite is retried with feedback. T5
  targets (Flux, SD3) allow up to four (#72; `test_refine.py::test_clip_prose_over_two_sentences_is_retried`).
- A rewrite is checked by `check_caption` plus the identity, budget and grounding rules; a failure is retried once with
  the problem as feedback, then the deterministic draft is kept (#53; #90).
- List rewrites with missing commas or a dangling participle fail the check (#90).
- An empty identity rewrite is a failure, not "nothing of this category": identity is the fallback bucket and usually
  the final caption (#112; `refine/refiner.py`; `test_refine.py::test_empty_identity_rewrite_is_rejected`). Other
  category variants may still be empty (`test_refine.py::test_category_rewrites_reject_identity_and_accept_empty`).

## Consequences

- Good: on 34 photos, CLIP-target prose fell from 42 to 27 words on average, and booru-style tags in list rewrites
  from 27/272 to 0/272 (`354b8f8`, the #72 squash commit).
- Good: with no endpoint, the first image falls back in about 40 ms and the captions equal the deterministic ones
  (#72, "Test plan").
- Bad: a default install expects `qwen3:8b` on local Ollama (`docs/refinement.md`).
- Bad: #90's prompt change was checked only by unit tests; no model was re-run (#90, "Needs a model re-run").

## When to revisit

Not recorded.

## Sources

- #53 (the refiner and its acceptance rules).
- #72 and commit `354b8f8` (on by default, all variants, CLIP-sized prose, outage cooldown).
- #86 and #90 (list checks); #104 and #112, item 3 (empty identity rejected).
- `CHANGELOG.md` 0.10.0 "Changed"; `docs/refinement.md`.
- `src/argus_lens/refine/refiner.py`; `tests/test_refine.py`.
