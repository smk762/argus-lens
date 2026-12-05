---
status: accepted
date: 2026-07-08
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [reconcile, verifiers, captions]
---

# 0004. Check disputed prose claims with an independent verifier, which may abstain but never guesses

## Context and problem

A prose model "sometimes just **makes stuff up**": it says the dress is blue when it's red, or that a hand is on a hip
when it isn't (#36). The assembly filters could only tell that a phrase was redundant, not that it was wrong (#36). The
idea was to ask "small, pointed questions about the exact things it gets wrong" and rewrite the prose to match, since
"Answering one specific little question is *much* easier — and more accurate — than writing a whole paragraph" (#36).

#41 built that as reconciliation: find where the prose contradicts the tags, "reusing the exact detector the eval
harness scores", ask a pluggable `AttributeVerifier` to adjudicate each, and rewrite the prose. Later, prose facts no
tag speaks to became *claims*: headcounts a photo tagger can't state (#120), names and quoted text (#122), and posture
words checked against a measured pose (#152).

## Decision drivers

- Reconcile must fix exactly what the eval measures: "Gate behind the eval harness — ship only if it measurably lowers
  the tag-contradiction rate" (#36); the detector is shared so "the same colour/pose/count logic drives both"
  (`src/argus_lens/reconcile/detect.py`).
- "a flaky VQA endpoint never breaks captioning" (#41).
- With no tag to break a tie, "neither model reading is trustworthy": the small VLM checking a count miscounted too
  (#120).
- Readers miss text: dropping every claim OCR didn't read "dropped **14 of 25 true claims**" on the lightbox tape
  (#142).

## Considered options

1. **A pluggable verifier per dispute, routed by claim kind.** Chosen in #41; routing added in #142 and #152.
2. **Cheapest first: Florence-2's own VQA and grounding tasks**, before adding Molmo (~8–17 GB VRAM) (#36). Both
   shipped as verifiers, with model-free `tag-prior` as the default (#41).
3. **For a contradicted claim, write the verifier's value in.** Rejected for claims: the exact figure is dropped
   instead, "six soldiers" becomes "several soldiers" (#120).
4. **For a wrong name, rewrite it in place.** Rejected: "a name rewritten in place reads badly in most positions", so
   the sentence is dropped (#122).
5. **Fix a wrong expression tag in the prose reconciler.** Rejected: "The prose reconciler only rewrites prose", so it
   "would have 'fixed' the prose in the wrong direction"; that check went into tag reconciliation (#113).

## Decision

- `Reconciler.reconcile` (`src/argus_lens/reconcile/reconciler.py`) detects disputes (prose contradicts a tag) and
  claims (prose states something no tag covers), asks the verifier about each, and rewrites only on a concrete verdict
  that differs from the prose. Verifiers are `tag-prior`, `florence`, `molmo`, `openai-compat` (#41), `ocr` (#142) and
  the pose verifier (#152), chosen with `--reconcile` (#41).
- A verifier abstains with `Verdict(value=None)`, which leaves the prose unchanged (`src/argus_lens/reconcile/types.py`).
  `tag-prior` abstains on every claim (#120); Florence abstains on counts (#113); a `None` verdict on a text claim
  abstains rather than crashing (#128).
- A verifier that raises is caught and counted in `errors`, and the prose stays as written (#41;
  `tests/test_reconcile.py::test_reconciler_survives_verifier_error`).
- Claims are routed by kind (`src/argus_lens/reconcile/verifiers/routing.py`): `text` to a reader chain that falls back
  and counts an error when every reader fails (#142), posture to argus-puppet only (#152). Those rules are
  [ADR-0006](0006-check-text-claims-over-http-and-drop-only-on-contradiction.md) and
  [ADR-0007](0007-check-posture-words-against-argus-puppet-over-http.md).
- Reconciling runs after the caption's GPU lease is released, so sibling calls never wait on it; a local GPU verifier
  leases around each model call (#189; [ADR-0008](0008-reconcile-after-the-captions-gpu-lease-is-released.md); [cortex ADR-0004](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0004-share-the-gpu-through-one-lease-contract.md)).
  Siblings are reached over HTTP, never imported ([cortex
  ADR-0002](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0002-share-code-through-cortex-and-talk-over-http.md);
  `CLAUDE.md` "Must never happen").

## Consequences

- Good: with no verifier, inference is "byte-for-byte unchanged" (#41), and a down verifier costs a check, not a
  caption.
- Good: every change is recorded with the verifier that decided (`ReconcileChange.source`, #142).
- Bad: detection is keyword-based, so a posture word used as a noun ("the sitting room") can still be rewritten
  (`src/argus_lens/reconcile/rewrite.py`); text-claim detection "is pattern-matching, so expect some misses and false
  positives" (#122).
- Bad: a check only helps when the verifier reads better than the captioning model; "The main lever is still a bigger
  VLM" (#122).

## When to revisit

Not recorded. #142 leaves open choosing the default text reader "from measured accuracy".

## Sources

- #36 (issue: the problem, the pointed-question idea, the eval gate); #41 (reconciler, four verifiers, error survival).
- #113 (count disputes, expression in tag reconciliation); #120 (claims, drop rather than replace); #122 (text claims,
  drop the sentence); #128 (a `None` verdict abstains); #142 (OCR reader, routing, the drop-on-contradiction rule);
  #152 (pose verifier); #189 (reconcile outside the lease).
- `src/argus_lens/reconcile/` module docstrings; `CLAUDE.md` "Conventions" (reconcile bullet) and "Must never happen"
  (Backends rows).
