---
status: accepted
date: 2026-10-25
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [backends, ram, licensing, dependencies]
---

# 0011. Vendor an inference-only RAM++ port, held to the upstream checkpoint's layout

## Context and problem

WD14 is an anime-biased tagger, and RAM++ (Recognize Anything) was chosen as the photo-domain tagger for the
photo-library vertical (#3). #14 scaffolded `RamBackend`, but loading and inference were stubbed, so `ram` could not be
selected (#60, "What happened"). argus-lightbox's gallery filters wanted short photo-domain tags, and prose from
Florence or Qwen does not replace them (#60, "Why it matters").

Upstream's code could not simply be installed: "it isn't on PyPI and pins `timm==0.4.12`, `fairscale` and CLIP from
git" (#61). A port carries its own risk: a renamed module attribute "would pass CI and then fail on the first real
load", because the checks that compare it with the checkpoint needed torch and CI installed none (#130).

## Decision drivers

- No dependency on an unpackaged upstream with pinned, git-sourced requirements (#61).
- The weights must load without pickled objects: `torch.load(weights_only=True)` (#61).
- The tag and threshold logic must be testable in torch-free CI (#61, `vocab.py` "is torch-free so CI can test it").
- A drift from the checkpoint must fail in CI, not on a user's first load (#130).
- Custom tags without retraining: RAM++ stores each tag as 51 CLIP-embedded descriptions, so new tags are new
  embeddings (#62, "Why this is possible").

## Considered options

1. **Vendor an inference-only port that needs only torch.** Chosen (#61).
2. **Depend on upstream's package.** Rejected: not on PyPI, and its pins (#61).
3. **For the layout check: a CPU-torch CI job, or a torch-free comparison against a fixture of key names.** #130 listed
   both; the second "is harder, because walking the module tree needs torch". #134 did both halves: a local CPU-torch
   job, and a fixture of every tensor's name and shape.

## Decision

- `src/argus_lens/backends/_ram/` is an inference-only port of RAM++ (Swin-L, 384 px): `swin.py` is Microsoft's MIT
  Swin code with timm's three helpers inlined, and `model.py` keeps only the two BERT cross-attention layers RAM++ runs,
  so `transformers` is not needed (#61). The upstream licence ships as `LICENSE-RAM` (Apache-2.0), and both licences
  stay with the code (`CLAUDE.md` "Conventions the code doesn't show").
- Anything missing on load beyond the recomputed Swin buffers and `reweight_scale` is a hard error
  (`_ram/vocab.py` `unexpectedly_missing`; #61).
- `tests/fixtures/ram_plus_checkpoint_layout.json` lists all 367 tensors of the real checkpoint with their shapes, and
  `tests/test_ram_backend.py::test_ram_plus_matches_every_checkpoint_tensor` requires a `RamPlus` parameter of the same
  name and shape for each. The fixture is regenerated only from the real checkpoint (#134; `CLAUDE.md` "Must never
  happen", RAM++ port rows).
- `_ram/vocab.py` and `_ram/packs.py` never import torch; the torch-free CI job proves it by importing them at module
  level (#134; `CLAUDE.md` row).
- Vocabulary packs are fp16 `embeddings.safetensors` of `len(tags) × 51` rows of 512 (CLIP ViT-B/16 text tower via
  `transformers`, avoiding upstream's git-installed CLIP), with a manifest; a pack tag replaces a built-in of the same
  name, and the same tag in two packs is a `PackError` (#70). Domain packs belong with whoever owns the domain (#62,
  "Scope stays in lens").

## Consequences

- Good: the port returned exactly the 19 tags of upstream's README demo, in fp32 and fp16, at about 740 MB peak VRAM
  (#61).
- Good: layout and pack-shape rules now run in CI on CPU torch (#134), and the shipped tag list × 51 is checked against
  the checkpoint's `label_embed` without torch
  (`test_ram_backend.py::test_bundled_vocabulary_matches_the_checkpoint_label_embed`).
- Bad: no tensor-level comparison with upstream's code was run; the published demo output is the reference (#61). One
  pack tag scored 0.498 against upstream's 0.5, unexplained (#70).
- Bad: a local `torch` CI job outside argus-ci, because `python-ci.yml` has no extra-index input (#134; builds on
  [cortex ADR-0006](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0006-ci-through-argus-ci-reusable-workflows-pinned-at-v1.md)).
- Bad: the real 3 GB checkpoint is never downloaded in CI; `test_real_weights_tag_a_scene` skips there (#134).

## When to revisit

Not recorded.

## Sources

- #3 and #14 (RAM++ as the photo tagger; the scaffold); #60 (the scaffold never worked).
- #61 (the vendored port, its licence, torch-free `vocab.py`, the load check).
- #62 and #70 (vocabulary packs, 51 × 512, merge rules).
- #130 and #134 (the CPU-torch job, the layout fixture and test).
- `CLAUDE.md` "Must never happen" (RAM++ port rows) and "Conventions the code doesn't show" (`_ram/` licences).
