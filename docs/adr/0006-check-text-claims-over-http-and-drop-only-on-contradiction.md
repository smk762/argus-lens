---
status: accepted
date: 2026-11-20
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [reconcile, ocr, boundaries]
---

# 0006. Check text claims against an OCR transcription read over HTTP, and drop one only when it is contradicted

## Context and problem

A small VLM misreads text and fills the gap with a plausible name: on the lightbox tape a Nobel diploma naming Henri
Becquerel came out as "Professor Henrik Bohr" (#87). No tagger speaks to text, so #122 made names and quoted strings
the prose says it reads into `text` claims, checked against a transcription of the image's text. At first the
transcription came from the verifier itself (Florence `<OCR>` in-process, or a VQA model asked to transcribe), and any
claim the transcription didn't contain lost its sentence (#122).

Two problems followed. "A general VLM misreads text and fills the gap with a plausible name, which is the failure this
check exists to catch", and the suite map says to read text with argus-retina's OCR image (#141). And a transcription
is rarely complete: OCR "misses curved, vertical and small scene text", so the first drop rule "dropped **14 of 25
true claims**" on the 19 tape images with checkable text, to catch 5 of 6 false ones (#142).

## Decision drivers

- Lens "stays MIT because it talks HTTP and never imports argus-retina" (#141); cortex
  [ADR-0002](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0002-share-code-through-cortex-and-talk-over-http.md).
- A wrong drop removes a true claim: the measured 14 of 25 (#142; `src/argus_lens/reconcile/text_claims.py`).
- "If the configured reader is unreachable, lens falls back to the next one ... It must never silently skip the
  check" (#141, "Decided").
- The default reader should come "from measured read accuracy ... and not from what we expect to win" (#141).

## Considered options

1. **Drop only on contradiction** (part of the claim read and part not, or a near miss on a word of five or more
   characters). Chosen: on the tape, "0 of 25 true claims dropped, 3 of 6 false caught" (#142).
2. **Drop any claim the transcription doesn't contain.** The #122 rule; rejected for the 14 of 25 (#142).
3. **Read text in-process (Florence `<OCR>`) or with a VQA model.** Kept as configurable readers, not the default
   when an OCR URL is set (#141, #142).

## Decision

The `ocr` verifier (`reconcile/verifiers/ocr.py`) reads text through cortex's `OcrClient` (argus-retina-ocr) and
answers only `text` claims; a failed read raises `OcrCheckFailed` instead of returning an empty transcript (#142).
`TextRoutingVerifier` (`reconcile/verifiers/routing.py`) sends text claims to a chain of readers
(`--text-verifier` / `LENS_TEXT_VERIFIER`, `ocr` when an OCR URL is set) and everything else to the `--reconcile`
verifier; a failing reader hands over to the next, `ReconcileChange.source` records which reader decided, and with
every reader down the error is counted, never skipped (#142). `is_contradicted` in `reconcile/text_claims.py` is the
drop rule, for every reader (#142). A `None` verdict abstains (#128). The OCR URL is `LENS_OCR_URL`, else
`ARGUS_OCR_URL`, through `argus_cortex.peers.peer_url`; a malformed one raises `PeerRefused` (#156). A source scan
refuses imports of argus-retina or an OCR engine (#142).

## Consequences

- Good: no true claim dropped on the tape; the tape transcripts are regression tests (#142,
  `tests/test_reconcile_ocr.py::test_tape_claims_drop_only_on_evidence`).
- Bad: half the false claims on the tape still pass (3 of 6 caught) (#142).
- Bad: detection is pattern-matching, "so expect some misses and false positives" (#122).
- Gap: the reader comparison #141 asks for was not run (Florence `<OCR>` and VQA "Not measured", #142).

## When to revisit

When the reader comparison on the tape images is run: if argus-retina-ocr doesn't beat Florence `<OCR>` and VQA
transcription, the default text source changes (#141, "Decided").

## Sources

- #87 (the misread-name failure), #122 (text claims, first drop rule), #128 (a `None` verdict abstains).
- #141 (the OCR reader, the fallback rule, the default from measured accuracy) and #142 (the `ocr` verifier, routing,
  the drop-on-contradiction rule and the tape figures).
- #156 (peer URL resolution, `PeerRefused`).
- `src/argus_lens/reconcile/text_claims.py` module docstring; `src/argus_lens/reconcile/verifiers/routing.py`.
- `CLAUDE.md` "Must never happen", the text-claim, OCR-import and malformed-URL rows under "Backends".
