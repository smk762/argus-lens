---
status: accepted
date: 2026-04-17
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [assembly, backends, captions]
---

# 0001. Run every backend's output through one assembly pipeline; the model is only an input

## Context and problem

A captioning model gives one shape of output: "BLIP gives you a sentence. WD14 gives you a flat tag list. Neither
knows whether you're training a LoRA, curating a dataset, or generating zero-shot" (`f06c37a`, README "Why Argus
Lens?"). A training caption needs identity traits left out, a zero-shot caption needs them first, and each target has
its own token limit: 60 for SDXL (CLIP), 200 for Flux and SD3 (T5) (README "What the assembly pipeline does").

Lens was built around that gap from its first commit: an "Assembly engine: classifier, filtering, noise scrubber,
variant builder with training/zeroshot specialisations and CLIP/T5 token budgets", local and cloud backends, and a
"HybridPipeline: any tag+prose backend combo with redundancy filtering" (`6ee07ad`). The README put it as "The model is
just an input source. The real value is what happens after inference" (`f06c37a`), and `CLAUDE.md` "What this is"
still says so.

## Decision drivers

- One image has to serve several uses: category variants plus `training`, `training_prose` and `zeroshot` (`6ee07ad`;
  README "One photo, in and out").
- A caption must be auditable: "Every removed phrase and every compaction decision is reported" (`f06c37a`), carried
  as `removed_phrases` and `compaction_notes` (README "What the assembly pipeline does").
- A backend's output kind has to be known, or a tagger's tags go down the prose path: before #61, a standalone
  backend was treated as a tagger only if `style == "anime"` or its name was `wd14`, "so `ARGUS_BACKEND=ram` would have
  sent its tags down the prose path" (#61).

## Considered options

1. **One assembly pipeline after any backend.** Chosen in `6ee07ad`.
2. **Use the model's caption as it comes.** Described as the "Typical captioner" column ("Single flat string", "Black
   box") in the README comparison table (`f06c37a`), not as an option lens weighed. Otherwise not recorded.

## Decision

- Every backend's output, tags, prose or both, goes through `assembly/composer.compose_caption_result`, which "takes
  raw tag and prose strings from any backend (local or cloud) and produces category-bucketed variants plus training
  and zeroshot specialisations" (`src/argus_lens/assembly/composer.py`). The steps are classify, filter, specialise,
  budget, diversify and enrich (README "What the assembly pipeline does").
- A hybrid pairs a tag backend with a prose backend (`HybridPipeline`, `src/argus_lens/backends/hybrid.py`), for
  example `hybrid:ram+florence2` (#61).
- A tagger sets `emits_tags = True` so a standalone tagger's output, or a hybrid's tag side, is routed as tags (#61;
  `CLAUDE.md` "Conventions"; `ArgusLens._emits_tags` in `src/argus_lens/engine.py`). WD14 and RAM++ set it.
- Changes to caption quality are made in the assembly steps, which apply to every backend: the tag-to-prose balance
  presets (#39), tag reconciliation (#92), lighting and action routing (#93) and whole-text token packing (#100).
- `AssemblyProfile` (#15) was added so the same normalised output could be assembled "for different downstream
  intents"; the trunk is the `lora_training` profile (`src/argus_lens/assembly/profiles.py`).
- Replay is the one path that skips assembly: it returns a recorded result verbatim ([ADR-0005](0005-replay-recorded-captions-verbatim-and-record-lineage-only-on-opt-in.md)).

## Consequences

- Good: a new backend gets every variant, the token budgets and the audit trail without its own assembly code
  (`6ee07ad`; `CLAUDE.md` "Conventions": register it in `engine._register_backends`).
- Good: a quality fix lands once for every backend (#92, #93, #100).
- Bad: assembly is rule-based on words, so some cases need more than it does. #93 leaves a tongue-out clause
  unclassified as action because "Fixing that needs clause-level multi-labelling".

## When to revisit

Not recorded.

## Sources

- `6ee07ad` (initial package: assembly engine, backends, `HybridPipeline`); `f06c37a` ("The model is just an input
  source", the comparison table).
- #15 (`AssemblyProfile`); #39 (hybrid balance presets); #61 (`emits_tags`); #92, #93, #100 (assembly fixes that apply
  to every backend).
- `CLAUDE.md` "What this is" and "Conventions"; README "What the assembly pipeline does".
- `src/argus_lens/assembly/composer.py`, `src/argus_lens/assembly/profiles.py`, `src/argus_lens/backends/hybrid.py`,
  `src/argus_lens/engine.py`.
