---
status: accepted
date: 2026-11-13
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [wire, api, provenance]
---

# 0003. Keep the `CaptionResult` wire schema additive, and record provenance without secrets

## Context and problem

Every captioning call returns a `CaptionResult`, a plain dataclass, and the HTTP endpoints send it as JSON via
`dataclasses.asdict()`. Its field names and the `caption_variants` keys are therefore "the wire format that
argus-studio, argus-lightbox and other clients read. Renaming any of them is a breaking change"
(`docs/caption-result.md`, added in #99). Lens has no versioned wire constant to signal such a change (CHANGELOG,
the `/health` `wire` field "empty: lens has no versioned wire constant").

Nothing checked that rule. #124 listed "`CaptionResult` field names and variant keys are the API" as UNENFORCED "(no
snapshot test)", and named "A snapshot test of `CaptionResult`'s fields, since lightbox depends on them" as a gap to
close first.

Later, argus-lightbox needed a "Captioned by" line, but a caption did not say which models made it: a hybrid's
`backend_name` is just `"hybrid"`, and no prose model or prompt preset was recorded (#188).

## Decision drivers

- Other repos read the JSON: argus-studio and argus-lightbox (`docs/caption-result.md`), and lightbox's "Captioned by"
  line (#188, smk762/argus-lightbox#21).
- A rule without a check is not a rule: an unenforced rule "gets a check, not more prose" (#124).
- "Never record the base URL or a key. A base URL can name a private host" (#188). Custom prompt text is recorded as
  `"custom"`, "not the text" (#188).

## Considered options

1. **Pin the schema with a test and only add to it.** Chosen in #132 and #190.
2. **Version the wire format.** Not recorded as considered.

For provenance, #188 proposed `tag`, `prose`, `prose_model` and `prompt_preset`; #190 added `tag_model` as well,
"beyond the issue's proposal", because "WD14 has several repos, so it costs nothing to record, and lightbox can ignore
it".

## Decision

- The `CaptionResult` fields, in order, the six category names and every `caption_variants` key (the categories plus
  `training`, `training_prose`, `zeroshot`) are pinned by `tests/test_wire_schema.py` (#132). Its docstring: "If one
  of these tests fails, the change needs a deliberate update here and a note in the changelog."
- New information goes into `metadata` as new keys. `metadata.backends` (#190) records `tag`, `tag_model`, `prose`,
  `prose_model` and `prompt_preset`, "additive, so existing readers are unaffected" (#188). Its keys are pinned by
  `tests/test_wire_schema.py::test_metadata_backends_keys_are_stable`.
- `metadata.backends` never holds a base URL, an API key or custom prompt text
  (`tests/test_caption_provenance.py::test_metadata_never_carries_the_url_the_key_or_custom_prompt_text`). It is set
  in `ArgusLens._finish`, so single, batch and stream captions and the lineage record all carry it (#190).
- Both rules are rows in `CLAUDE.md` "Must never happen" (Wire schema).

## Consequences

- Good: a rename or a dropped key fails CI before a release reaches studio or lightbox (#132).
- Good: a caption can be traced to the models that made it, in the result and in the cortex lineage store (#188,
  #190).
- Bad: a field or key can't be renamed or removed without a coordinated, deliberate break across the readers
  (`tests/test_wire_schema.py` docstring).

## When to revisit

Not recorded.

## Sources

- #99 (`docs/caption-result.md`, the "breaking change" sentence).
- #124 (issue: the wire-schema rule was unenforced); #132 (`tests/test_wire_schema.py`, the CLAUDE.md table).
- #188 (issue: `metadata.backends`, no URL, key or custom text); #190 (the change, `tag_model`,
  `tests/test_caption_provenance.py`); smk762/argus-lightbox#21.
- `CLAUDE.md` "Must never happen" (Wire schema rows); `docs/caption-result.md`; CHANGELOG (`/health` `wire` field).
