# Reconciliation

Fixes for colour, pose, headcount and text where the prose contradicts the tags or the pixels.

Florence-2 sometimes hallucinates a colour or hand position, and a small VLM can state the wrong number of people. Reconciliation finds the attributes where the prose *contradicts* the tags (the same detector the eval harness uses) and asks a pluggable **verifier** to adjudicate each, then rewrites the prose to match:

```python
from argus_lens import ArgusLens
from argus_lens.reconcile import build_verifier

# Model-free: trust the (usually more reliable) WD14 tags over the prose
engine = ArgusLens(backend="hybrid", verifier=build_verifier("tag-prior"))

# Or verify against the pixels / a VQA model:
engine = ArgusLens(backend="hybrid", verifier=build_verifier(
    "openai-compat", base_url="http://localhost:11434/v1", model_id="llama3.2-vision"))
```

| Verifier | How it adjudicates | Needs |
|---|---|---|
| `tag-prior` | trusts the tag value (no image) | nothing — default, fully deterministic |
| `openai-compat` | asks a served vision model "what colour is the dress?" | a running OpenAI-compatible endpoint (`httpx` only) |
| `florence` | grounds the subject to a box, samples the pixels | `[torch]` (reuses Florence-2's unused grounding task; native weights, no remote code) |
| `molmo` | asks Molmo, which can point at pixels | `[torch]` + ~8–17 GB VRAM + `HF_TRUST_REMOTE_CODE=true` (Molmo ships its own model code) |
| `ocr` | answers only `text` claims, with [argus-retina](https://github.com/smk762/argus-retina)'s OCR server (RapidOCR PP-OCRv6 small, CPU); abstains on colour, pose and count | a running `ghcr.io/smk762/argus-retina-ocr` at `--ocr-url` / `LENS_OCR_URL` / the suite-wide `ARGUS_OCR_URL` (HTTP only; lens never imports retina) |
| `pose` | answers only posture (`pose` disputes, `posture` claims) from [argus-puppet](https://github.com/smk762/argus-puppet)'s measured stance; abstains on colour, count and text | a running argus-puppet (wire 1.1, with stance labels) at `LENS_POSE_URL` (env only; HTTP only, lens never imports puppet) |

**Headcount disputes** (`kind: "count"`) need an exact count on both sides: numbered headcount tags (`1girl, 2boys`; not `multiple_girls` or `6+boys`) and exactly one stated headcount in the prose ("six soldiers", "3 people"). `tag-prior` resolves to the tag count, and the VQA verifiers ask "how many people are visible". The rewrite changes only the number ("six soldiers" → "three soldiers") and never to a singular. A count inside a collective phrase counts too ("a group of six soldiers").

**Unchecked headcounts** (#87). Photo taggers such as RAM++ emit no headcount tags, so there is nothing to dispute. When the prose states exactly one headcount and the tags state none, that count becomes a *claim* (an `AttributeDispute` with empty `tags_say`, from `detect_claims`) and the verifier is asked "how many people are visible". If it agrees or abstains, the prose stands. If it disagrees, the number is **dropped**, not replaced: "a group of six soldiers" becomes "a group of soldiers", "the six soldiers" becomes "the soldiers", and "six soldiers" becomes "several soldiers". With no tag to break the tie, two model readings that disagree mean neither count is trustworthy. The change records `now: "unstated"` and the verifier's answer in `verified`. `tag-prior` and `florence` abstain on count claims, so this needs a VQA verifier (`openai-compat` or `molmo`). Claims are not contradictions, so the eval contradiction rate does not count them.

**Unchecked text** (#87). A small VLM misreads text and fills the gap with a plausible name: a Nobel diploma for Henri Becquerel came out as "an event for Professor Henrik Bohr". Names and quoted strings the prose says it read become one `text` claim: a quoted string (`reads "N.Y. PUBLIC LIBRARY"`), a capitalised name after a reading verb (`signed by`, `titled`, `inscribed with`, …), or a titled name (`Professor`, `Dr.`, `General`, …) in a sentence about written material (a diploma, sign, page, inscription, …). A possessive (`Dr. Smith's door`) or a famous face named without any written material is not a claim. The text reader transcribes the image's text once: `ocr` asks retina's OCR server, `florence` runs its `<OCR>` task, and `openai-compat` and `molmo` are asked to transcribe. A claim is confirmed when each of its words, titles aside, appears in the transcription, allowing for OCR noise, words run together ("N.Y.PUBLIC") and dropped accents. A claim the transcription **contradicts** drops **its sentence**, since rewriting a name in place rarely reads well. Contradicted means the reader saw that text and read something else: part of the claim was read and part wasn't ("Henri Becquerel" for "Professor Henrik Bohr"), or a word of five or more characters was a near miss ("72801-H" for "72804 H"). A claim nothing of which was read is kept, because transcriptions are rarely complete: OCR misses curved, vertical and small scene text, and dropping every unread claim removed 14 of 25 true claims on the lightbox tape images (#141). No legible text abstains, and one-sentence prose is kept. `tag-prior` abstains.

**Choosing the text reader** (#141). With `--ocr-url` or `LENS_OCR_URL` set (or, when that is blank, the suite-wide `ARGUS_OCR_URL`; `LENS_OCR_URL=off` ignores it), `text` claims go to retina OCR while everything else goes to the `--reconcile` verifier: `--reconcile openai-compat` with OCR asks the VQA model for counts and colours and OCR for names. `--text-verifier` (or `LENS_TEXT_VERIFIER`) picks another reader: `ocr`, `florence`, `openai-compat` or `molmo`. When the text reader fails (the OCR server is down, say), the `--reconcile` verifier reads the text instead if it can, and `ReconcileChange.source` names the reader that decided. With no reader left the error is counted, never skipped silently. `--reconcile ocr` checks text claims alone.

**Posture against the measured pose** (argus-puppet#1). With `LENS_POSE_URL` set (or, when that is blank, the suite-wide `ARGUS_PUPPET_URL`; `LENS_POSE_URL=off` turns the check off whatever the suite-wide name says), posture goes to [argus-puppet](https://github.com/smk762/argus-puppet)'s `POST /pose` ahead of the `--reconcile` verifier (`--reconcile pose` checks posture alone). Lens reads the stance label puppet puts on its primary person (`labels.stance`, wire 1.1) and never derives one from keypoints itself. Puppet's stances map onto lens's posture words in one table (`STANCE_RULES` in `reconcile/verifiers/pose.py`): `seated` is lens's `sitting`; `standing` rules out `sitting` and `crouching`; `seated` and `crouching` rule out `standing`; `lying` and `jumping` rule out nothing, since a reclined sit or a star pose struck on the ground reads that way too. Puppet has no `kneeling` or `squatting`, so a claim using either is never judged. Puppet assumes gravity points down the image, which is why `standing` does not rule out `lying` (an overhead shot of someone lying flat reads as standing).

* A **`pose` dispute** (tags and prose disagree) is corrected only when the tags and the measured stance agree ("sitting" with `standing` tags and a standing measurement becomes "standing"). A measurement that confirms the prose keeps it, and so does one that rules out the tag word. When puppet can't judge, the `--reconcile` verifier decides as it did before.
* A **`posture` claim** (the prose's one posture word, no posture tag) the measurement contradicts is **dropped**: "a woman sitting on a bench" becomes "a woman on a bench". A word that is the clause's whole predicate ("she is lying down.") is kept rather than mangled. Two different posture words (several people), or a word naming a thing ("a sitting room"), make no claim.
* Pose words are never added to prose that has none.
* Puppet abstains when the image has nobody or **more than one person** (the caption's subject may not be puppet's primary; lens has no primary subject to align with), when the stance is `unknown`, and against a 1.0 server, whose people carry no `labels`.
* A **failed read** (unreachable, an error status, a 503 that outlasts two `Retry-After` retries, an answer that is not a 1.x `PoseResult`) is a counted reconcile error and never a fallback: the posture word stays exactly as written. `X-Argus-Priority` is `interactive` for a single caption and `batch` inside a batch, matching lens's own lease kinds. Without `LENS_POSE_URL` nothing changes and no verifier is asked about posture claims.

**Self-contradicting affiliation** (#87). Prose that names one Civil War side and describes the other side's uniform colour (Union blue, Confederate grey or butternut) loses the side: "a Union Army soldier in a gray uniform" becomes "a soldier in a gray uniform". It needs no model and runs with any verifier, `tag-prior` included. Prose naming both sides or both colours, or a side not attached to a military noun ("the Soviet Union"), is left alone. The change is recorded as `kind: "affiliation"` with `source: "prose"`.

Measure the effect with the eval harness — `--reconcile` runs the verifier before scoring, so the contradiction rate shows the improvement directly:

```bash
argus-lens eval ./images/ -o before.json
argus-lens eval ./images/ --reconcile tag-prior --baseline before.json
```

## Tag reconciliation

Before tags are bucketed, assembly settles tagger output that contradicts itself, the prose or the pixels: `girl`/`boy` next to `woman`/`man` is dropped unless the prose names a child (with no prose at all, both are kept), and `man`+`woman` on a portrait the prose describes as one sex keeps only that one. `beard` becomes `mustache` when the prose names a moustache and no beard (RAM++ has no moustache tag); when the prose says nothing about facial hair, `beard` is kept. `smile`/`laugh`/`grin` is dropped when the prose describes a different expression (tongue out, frowning, crying, a serious face) and never mentions smiling; a prose silent on expression keeps the tag. On a black-and-white or toned image (a cheap Cb/Cr spread check on the pixels), the bare `black`/`white` tags become one `monochrome` tag. `raw_tags` keeps the tagger's output, and `metadata["reconciled_tags"]`, `metadata["tag_reconcile"]` (`dropped`, `added`, `notes`) and `metadata["monochrome"]` record the result. The refiner sees the reconciled tags, may not reintroduce a dropped term the prose doesn't name, and on a monochrome image rejects colour+noun pairs (`black beard`) that no input states.
