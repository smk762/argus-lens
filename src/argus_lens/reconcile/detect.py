"""Find the attribute disputes between tags and prose, and the prose claims nothing checks.

Disputes reuse the eval harness's contradiction detector, so the reconciler
fixes exactly what the eval metric measures: the same colour/pose/count logic
drives both. Claims (#87) are prose facts no tag speaks to, such as a headcount
from a photo tagger that emits no headcount tags. They are not contradictions,
so the eval metric does not count them; only a verifier that looks at the image
can check them.
"""

from __future__ import annotations

import re

from argus_lens.assembly.subjects import exact_prose_counts, exact_tag_count
from argus_lens.contradiction import split_tags, tag_prose_contradiction, words_of
from argus_lens.reconcile.text_claims import detect_text_claims
from argus_lens.reconcile.types import AttributeDispute
from argus_lens.types import CaptionResult
from argus_lens.vocabulary import POSE_TERMS


def detect_disputes(tags: str, prose: str) -> list[AttributeDispute]:
    """Return the colour/pose attributes where *prose* contradicts *tags*."""
    detail = tag_prose_contradiction(CaptionResult(final_caption="", raw_tags=tags, raw_prose=prose))
    return [
        AttributeDispute(
            kind=d["kind"],
            subject=d["subject"],
            tags_say=tuple(d["tags_say"]),
            prose_says=tuple(d["prose_says"]),
        )
        for d in detail["details"]
    ]


def detect_claims(tags: str, prose: str) -> list[AttributeDispute]:
    """Return the prose claims the tags can neither confirm nor contradict, for a verifier to check.

    A claim is an :class:`AttributeDispute` with empty ``tags_say``. Two kinds:

    * ``count``: a single exact headcount in the prose ("six soldiers") when the
      tags state none (RAM++, or WD14 with only ``multiple_*``). Several prose
      headcounts ("two women and three men") are skipped, as for disputes.
    * ``text``: the names and quoted strings the prose says it read
      ("a diploma for Professor Henrik Bohr"), all in one claim so the verifier
      transcribes the image once (see :mod:`argus_lens.reconcile.text_claims`).
    * ``posture``: the one posture word the prose uses ("a woman sitting on a
      bench") when the tags use none. Two different posture words ("one standing,
      one sitting") describe several people and are skipped, as is a posture
      word naming a thing ("a sitting room", "a standing desk"). The word must be
      about a person (#182): puppet measures a person, so "a dog sitting next to
      a woman" is no claim. Only a verifier that ``reads_pose`` (argus-puppet)
      is asked about it.
    """
    claims: list[AttributeDispute] = []
    if exact_tag_count(split_tags(tags)) is None:  # with a tag count, detect_disputes compares the two
        counts = exact_prose_counts(prose)
        if len(counts) == 1:
            claims.append(
                AttributeDispute(kind="count", subject="people", tags_say=(), prose_says=(str(counts[0][0]),))
            )
    posture = _prose_posture(prose)
    if posture is not None and not set(words_of(tags.replace(",", " "))) & POSE_TERMS:
        claims.append(AttributeDispute(kind="posture", subject="posture", tags_say=(), prose_says=(posture,)))
    texts = detect_text_claims(prose)
    if texts:
        claims.append(AttributeDispute(kind="text", subject="text", tags_say=(), prose_says=tuple(texts)))
    return claims


# A posture word followed by one of these names a thing, not how someone holds themselves.
_POSTURE_NOUN_USE = re.compile(
    r"\b(?:sitting|standing|lying)\s+(?:rooms?|areas?|desks?|ovations?|water|stones?|orders?)\b",
    re.IGNORECASE,
)


# Who a posture word can be about. Puppet measures a person, so a word about anything else is not its to judge.
_PERSON_SUBJECTS: frozenset[str] = frozenset(
    {
        *("man", "men", "woman", "women", "girl", "girls", "boy", "boys", "person", "people"),
        *("child", "children", "kid", "kids", "lady", "ladies", "gentleman", "guy", "teen", "teenager"),
        *("toddler", "baby", "model", "figure", "soldier", "soldiers", "officer", "couple", "someone"),
        *("she", "he", "they", "her", "him"),
    }
)
# Words that sit between a subject and its posture word without changing who it is about:
# "a man IS smiling AND standing", "a woman, sitting, reads", "she is QUIETLY sitting".
_SUBJECT_GAP = frozenset(
    {"is", "are", "was", "were", "be", "being", "been", "who", "that", "and", "also", "still", ","}
)
# Words between a sentence-opening posture phrase's comma and its subject: "Standing in a field, A YOUNG man waves."
_SUBJECT_LEAD = frozenset({"a", "an", "the", "one", "this", "that", "her", "his", "their", "young", "old", "elderly"})
_SENTENCE = re.compile(r"[^.!?]+")
_TOKEN = re.compile(r"[a-z]+|,")


def _prose_posture(prose: str) -> str | None:
    """The one posture word *prose* uses about someone, or ``None`` for none, several, or one not about a person."""
    prose = _POSTURE_NOUN_USE.sub(" ", prose)
    terms = set(words_of(prose)) & POSE_TERMS
    if len(terms) != 1:
        return None
    term = next(iter(terms))
    return term if _always_about_a_person(prose, term) else None


def _always_about_a_person(prose: str, term: str) -> bool:
    """Whether every use of *term* in *prose* has a person as its subject (#182).

    Without a parser this reads the nearest word before the posture word, past
    auxiliaries, conjunctions, adverbs and other participles ("a man is smiling
    and standing"). A sentence that opens with it ("Standing in a field, a man
    waves") takes the subject after its comma. Any use it can't place on a
    person ("a dog sitting", "a woman in a dress sitting") means no claim: an
    unchecked word stays as written, while a wrong claim drops a correct one.
    """
    for sentence in _SENTENCE.findall(prose.lower()):
        tokens = _TOKEN.findall(sentence)
        for i, word in enumerate(tokens):
            if word == term and not _has_person_subject(tokens, i):
                return False
    return True


def _has_person_subject(tokens: list[str], i: int) -> bool:
    """Whether the posture word at ``tokens[i]`` is about a person."""
    # Another participle is skipped only when a gap word joins it to the posture word ("smiling AND standing"):
    # a bare "-ing" word right before it is a noun as often as not ("a duckling standing", "a building standing").
    j = i - 1
    joined = False
    while j >= 0:
        word = tokens[j]
        if word in _SUBJECT_GAP:
            joined = True
        elif word.endswith("ing") and joined:
            joined = False
        elif not word.endswith("ly"):
            break
        j -= 1
    if j >= 0:
        return tokens[j] in _PERSON_SUBJECTS
    # The sentence opens on the posture phrase: its subject follows the phrase's comma.
    if "," not in tokens[i:]:
        return False
    after = tokens[tokens.index(",", i) + 1 :]
    subject = next((t for t in after[:4] if t not in _SUBJECT_LEAD), None)
    return subject in _PERSON_SUBJECTS
