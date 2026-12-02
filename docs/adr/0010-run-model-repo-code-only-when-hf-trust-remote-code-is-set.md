---
status: accepted
date: 2026-04-17
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [security, models]
---

# 0010. Run Python from a model repository only when `HF_TRUST_REMOTE_CODE` is set, in every loader

## Context and problem

`trust_remote_code` "executes arbitrary Python from the model repository at load time" (`docs/backends.md` "Remote
code"). The Florence-2 caption backend moved to the natively supported `florence-community/Florence-2-base` weights,
with the legacy `microsoft/` weights "available via HF_TRUST_REMOTE_CODE=true" (`cb098c1`).

The rule covered only that backend. Both reconcile verifiers hardcoded `trust_remote_code=True`, so
"`--reconcile` with the Florence verifier runs any Python in whatever repo `model_id` points at, and the env flag
never gates it", although its default weights didn't need remote code (#131). It was found while writing the
must-never table (#131, #132).

## Decision drivers

- The README promised remote code is off by default (#131).
- A refusal at load time would be invisible: "The reconciler catches verifier errors per dispute and logs them as
  warnings, so a refusal at load time would have shown up as a verifier that always abstains" (#133).
- Molmo always needs remote code (#133).

## Considered options

For Molmo, #131 offered: (1) honour `HF_TRUST_REMOTE_CODE` and refuse with a clear message when it is off, or (2)
have the README say plainly that choosing Molmo means trusting remote code. #133 took (1). No other options are
recorded.

## Decision

`argus_lens/remote_code.py` is the one place that resolves the flag: an explicit argument, else
`HF_TRUST_REMOTE_CODE`, off by default, with `RemoteCodeRefused` (a `ValueError`) (#133).
`backends/florence2.load_florence` is the one Florence loader, used by the caption backend and the `florence`
verifier: native weights without the flag, the legacy path with it, and legacy weights named without the flag are
refused (#133). The `molmo` verifier refuses to build without the flag, unless an `answer_fn` is injected (#133). Both
refuse at construction, and the CLI turns the refusal into a `--reconcile` usage error (#133). An AST scan fails on a
literal `trust_remote_code=True` outside the allowed places
(`tests/test_remote_code.py::test_no_loader_hardcodes_remote_code_on`, #133). WD14 and RAM++ load static weights and
never run remote code (`docs/backends.md`).

## Consequences

- Good: the flag gates every loader, and each loader's default is tested (`tests/test_remote_code.py`,
  `tests/test_florence2_backend.py::test_remote_code_is_off_by_default`; `CLAUDE.md` "Must never happen").
- Bad: `--reconcile molmo` now needs `HF_TRUST_REMOTE_CODE=true` (#133).
- Gap: the native Florence class was "Not checked against real weights" for grounding (#133); Florence `<OCR>` on the
  tape went unmeasured because the cached legacy weights need remote code (#142).

## When to revisit

Not recorded.

## Sources

- `cb098c1` (native Florence-2 weights; legacy weights behind `HF_TRUST_REMOTE_CODE`).
- #131 and #133 (the verifiers honour the flag; `remote_code.py`; the source scan).
- #132 (the must-never table, which found the gap) and #142 (the unmeasured Florence `<OCR>`).
- `docs/backends.md` "Remote code (`trust_remote_code`)"; `README.md` "Security".
- `CLAUDE.md` "Must never happen", the `HF_TRUST_REMOTE_CODE` row.
