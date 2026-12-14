---
status: accepted
date: 2026-12-14
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [immich, write-back]
---

# 0024. Write prose as the Immich description

## Context and problem

`POST /immich/caption/stream` writes `final_caption` to each asset's description, and `final_caption` is the
variant `target_category` names. The Immich request took the sidecar endpoints' default, `identity`, a subject
tag list meant for a training `.txt`. In Immich a person reads that description, and the list read like
`sun, stand, baby elephant, horizon, the bird is a hummingbird, as it is flying towards the` (#287).
`docs/immich.md`'s Python example wrote `zeroshot` instead, so the docs and the server disagreed.

## Decision drivers

- The description is shown to a person under the photo and searched by Immich's text search. Sentences read
  better there than a list.
- The tags already carry the keywords: they come from the tagger's `raw_tags`, whichever variant is chosen.
- One or two sentences fit Immich's description panel. A tighter budget also keeps less of the prose model's
  invented detail.

## Considered options

Compared over a 14-photo album (hybrid `ram+florence2`, lens 0.19.0):

1. **`training_prose`, default `sdxl` budget.** Chosen: one or two clean sentences per photo.
2. **`training_prose`, `flux` budget.** Four or five sentences, carrying more of Florence's mistakes (a
   "hummingbird" beside the elephant). Left to the caller (`target_backend: "flux"`).
3. **`zeroshot`.** Long clauses spliced with commas; reads as neither a list nor prose.
4. **`identity`** (the old default). A tag list that repeats the tags, sometimes with a clipped prose fragment.

## Decision

`ImmichCaptionRequest.target_category` defaults to `training_prose`. Every other endpoint keeps `identity`, the
default for training sidecars. A request that names `target_category` gets that variant, as before.

## Consequences

- A run that omits `target_category` writes sentences. With the default `refresh` mode, the next run replaces the
  descriptions lens wrote earlier ([ADR 0021](0021-never-replace-an-immich-description-lens-did-not-write-unless-asked.md)
  still keeps a person's).
- A backend that returns no prose (a tagger alone, or prose that was all identity clauses) gets `training_prose`'s
  fallback, the `training` list, which drops and shuffles tags at random. The Immich description takes `identity`
  instead, so a `refresh` run does not rewrite it with a new shuffle each time.
- `training_prose` drops identity clauses (hair, eyes, skin) because a LoRA learns them visually, so the description
  leaves them out too. The tags still carry what the tagger saw.
- argus-studio sends its own category picker value, so only API and scheduled callers that omit the field change.
