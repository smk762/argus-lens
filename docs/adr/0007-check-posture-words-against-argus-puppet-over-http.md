---
status: accepted
date: 2026-11-21
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [reconcile, pose, boundaries]
---

# 0007. Check posture words against argus-puppet's measured stance over HTTP, and never let a failed read change one

## Context and problem

"Captioners get posture wrong as easily as colour. Until now, a pose dispute could only be settled by trusting the
tags or by asking a VLM. Puppet measures the pose instead" (#152). argus-puppet's wire 1.1 labels each person's stance
from their keypoints; lens's side of phase 3 of smk762/argus-puppet#1 reads that label to confirm, correct or drop a
posture word in the prose (#152).

Puppet's stances don't map one-to-one onto lens's words: `crouching` spans lens's crouching, squatting and kneeling on
the heels, and an overhead shot of someone lying flat reads `standing` (#152, "Behaviour"). A wrong correction is
worse than none (`src/argus_lens/reconcile/verifiers/pose.py`, the `STANCE_RULES` comment).

## Decision drivers

- Lens never imports argus-puppet and never derives labels from keypoints (#152); cortex
  [ADR-0002](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0002-share-code-through-cortex-and-talk-over-http.md).
- Images go only where the operator pointed them: the URL comes from the environment only (#152).
- "A failed pose read never causes a rewrite" (#152).
- A wrong claim drops a correct word, while an unchecked word stays as written (#187).

## Considered options

1. **An HTTP `pose` verifier with one stance table, asked before the `--reconcile` verifier.** Chosen (#152).
2. Other approaches to pose checking are not recorded. For which words count as claims, #182 offered "a person
   subject" (chosen in #187) or skipping a word directly after a non-human noun.

## Decision

`PoseVerifier` and `PuppetClient` (`reconcile/verifiers/pose.py`) send `POST /pose` through `argus_cortex.net.fetch`
with the configured host:port as the only allowed host, follow no redirects, retry a 503 twice per `Retry-After`, and
require `puppet_version` major 1 (#152). The URL is `LENS_POSE_URL`, else the suite-wide `ARGUS_PUPPET_URL`, through
`argus_cortex.peers.peer_url`; a malformed one raises `PeerRefused` (#156). `STANCE_RULES` is the one stance-to-word
table, with a reason per row from puppet's label rules (#152; `CLAUDE.md` "Conventions"). `PoseRoutingVerifier`
(`routing.py`) sends a tag/prose `pose` dispute to puppet first, and when puppet abstains the `--reconcile` verifier
decides; a `posture` claim goes to puppet alone (#152). A dispute is corrected only when the tags and the stance agree;
a contradicted claim's word is dropped; no posture word is ever added; several people, an `unknown` stance or a word
puppet can't judge (`kneeling`, `squatting`) abstain (#152). A failed read (down, busy past retries, an error status,
a wrong major) raises `PoseCheckFailed`, counted as an error with no fallback, and the word stays as written (#152). A
claim needs a person or pronoun as the subject of every use of the word (#187).

## Consequences

- Good: with no puppet URL nothing changes (#152); the rules above are tested in `tests/test_reconcile_pose.py`
  (`CLAUDE.md` "Must never happen", the pose rows).
- Bad: lens's `kneeling` and `squatting` are never judged (#152).
- Bad: "a woman in a red dress sitting" is no longer checked (#187).
- Left for later: a cortex `PoseClient` and growing either vocabulary (#152, "Follow-ups").

## When to revisit

Not recorded.

## Sources

- smk762/argus-puppet#1 (the epic, phase 3).
- #152 (the verifier, client, `STANCE_RULES`, routing and failure rules).
- #156 (peer URL resolution, `PeerRefused`).
- #182 and #187 (posture claims need a person subject).
- `src/argus_lens/reconcile/verifiers/pose.py` module docstring; `src/argus_lens/reconcile/verifiers/routing.py`.
- `CLAUDE.md` "Must never happen" (the pose rows under "Backends") and "Conventions the code doesn't show".
