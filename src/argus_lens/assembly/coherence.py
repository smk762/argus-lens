"""Caption coherence — post-check and light repair of assembled captions.

Assembly splits prose on clause boundaries and recombines fragments under a
budget, which can leave disjointed pieces: a dangling ``and``, an orphaned
``She.``, a fragment ending in ``holding a``. This module is the last step
of every variant:

* :func:`check_caption` lists what is wrong (used as a QA gate, and to
  validate LLM rewrites from :mod:`argus_lens.refine`).
* :func:`repair_caption` fixes what can be fixed deterministically and drops
  what cannot.

Two caption shapes are handled: ``"list"`` (comma-separated tags/phrases,
the CLIP-style variants) and ``"prose"`` (sentences, ``training_prose``).
"""

from __future__ import annotations

import re
from typing import Any

# Words that cannot end a fragment ("holding a", "in front of", "and"). Not "her": unlike "his" or "their" it is
# also an object pronoun, and "a man embracing her" ends correctly on it.
_TRAILING_FUNCTION_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "of",
        "with",
        "in",
        "on",
        "at",
        "to",
        "from",
        "by",
        "for",
        "into",
        "onto",
        "while",
        "as",
        "is",
        "are",
        "was",
        "were",
        "has",
        "have",
        "his",
        "their",
        "its",
        "which",
        "who",
        "that",
        "near",
        "behind",
        "under",
        "over",
    }
)
# Words that cannot start a list fragment ("and wearing a hat", "while she ...").
_LEADING_CONNECTIVES = re.compile(r"^(?:and|or|but|while|whereas|as well as|which is|who is|which|who|also)\s+", re.I)
_PRONOUN_ONLY = re.compile(r"^(?:she|he|they|it|her|him|them|this|that|there)\W*$", re.I)
_LEADING_PRONOUN = re.compile(r"^(She|He)\s+(?=\w)")
# Plural subjects, irregular plural nouns included: they don't end in -s, so "the people may be" would read singular.
_PLURAL_SUBJECTS = frozenset(
    {"they", "we", "you", "these", "those", "both", "many", "several", "some"}
    | {"people", "children", "men", "women", "police", "feet", "teeth", "mice", "geese", "cattle"}
)
_SINGULAR_SUBJECTS = frozenset({"he", "she", "it", "this", "that", "one", "someone", "something", "everything"})


def _modal_be(match: re.Match[str]) -> str:
    """``<word> may be`` with the hedge dropped: ``is`` after a singular subject, ``are`` after a plural one.

    A noun's number is only guessed: a plain ``-s`` ending ("trees") reads plural, so the hedge is left alone
    there rather than risk "the trees is". ``glass``, ``bus`` and ``status`` read singular.
    """
    word = match.group(1)
    lowered = word.lower()
    if lowered in _PLURAL_SUBJECTS:
        return f"{word} are"
    if lowered in _SINGULAR_SUBJECTS or not lowered.endswith("s") or lowered.endswith(("ss", "us", "is")):
        return f"{word} is"
    return match.group(0)


# A field label at the start of a line: one to three words, the first capitalised and not an article or a
# pronoun, so "A woman holds a sign reading: Welcome home" is a sentence, not a label.
_LABEL = re.compile(
    r"^\s*(?!(?:A|An|The|This|That|These|Those|She|He|It|They|There|Here|We|I)\b)"
    r"[A-Z][\w&-]*(?:[ /][\w&-]+){0,2}:\s+",
    re.M,
)
# A bare "appear/seem to be" becomes "are" only after a subject: after an auxiliary or a negation
# ("does not appear to be", "would seem to be") the rewrite would leave "does not are", so it is left alone.
_AUXILIARIES = ("do", "does", "did", "not", "cannot", "can", "could", "would", "will", "shall", "should", "may")
_NO_AUX_BEFORE = "".join(rf"(?<!\b{w}\s)" for w in (*_AUXILIARIES, "might", "must")) + r"(?<!n't\s)"
_HEDGES: tuple[tuple[re.Pattern[str], Any], ...] = (
    (re.compile(r"\bwhat (?:appears|seems) to be\s+", re.I), ""),
    (re.compile(r"\b(?:appears|seems) to be\b", re.I), "is"),
    (re.compile(_NO_AUX_BEFORE + r"\b(?:appear|seem) to be\b", re.I), "are"),
    (re.compile(r"\b(?:possibly|probably|perhaps|presumably|likely)\s+", re.I), ""),
    # The modal says nothing about number, so the word before it decides "is" or "are" (_modal_be).
    (re.compile(r"\b(\w+)\s+(?:may|might|could) be\b", re.I), lambda m: _modal_be(m)),
)
_MARKDOWN = (
    (re.compile(r"\*\*|__|`"), ""),
    (re.compile(r"^\s*#{1,6}\s*", re.M), ""),
    (re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+", re.M), ""),
    (_LABEL, ""),  # "Subject: ..." / "Setting: ..." / "Hair color: ..."
)
# Sentence-initial captioner openers: "In this image, ...", "The photo depicts ...",
# "Photograph of ...". Removed with the following text re-capitalised.
_OPENER = re.compile(
    r"(^|(?<=[.!?])\s+)"
    r"(?:(?:in|within) (?:this|the) (?:image|photo|photograph|picture|scene|shot),?\s*"
    r"|(?:this|the) (?:image|photo|photograph|picture|scene) (?:shows|depicts|features|captures|is|presents|portrays)\s+"
    r"(?:(?:a|an) (?:close-up |candid |portrait )?(?:photograph|photo|picture|image|shot) of\s+)?"
    r"|(?:this|it) is (?:a|an) (?:close-up |candid |portrait |detailed |vintage |colou?r )?"
    r"(?:photograph|photo|picture|image|shot) (?:of|showing|depicting)\s+"
    r"|(?:(?:a|an) )?(?:close-up |candid |portrait )?(?:photograph|photo|picture|image|shot) of\s+"
    r"|(?:here )?we (?:can )?see\s+)",
    re.I,
)
# "she is wearing a robe" / "she has wavy hair" lead-ins inside tag lists.
# Not applied when a second predicate follows ("she has red hair and is
# smiling"): stripping the subject there would leave "red hair and is smiling".
_PRONOUN_LEAD = (
    (re.compile(r"^(?:she|he|they|it)\s+(?:wears|wear)\s+", re.I), "wearing "),
    (re.compile(r"^(?:she|he|they|it)\s+(?:is|are|was|were|has|have|had)\s+(?:all\s+)?", re.I), ""),
)
_SECOND_PREDICATE = re.compile(r"\b(?:and|but)\s+(?:is|are|was|were|has|have|wears|holds|looks)\b", re.I)
# A list fragment that starts mid-phrase and then predicates: "long hair and is smiling".
_SUBJECTLESS_PREDICATE = re.compile(
    r"^(?!(?:she|he|they|it|the|a|an|this|that|one|another|two|three|her|his|their)\b)[\w\s-]+?\s+and\s+(?:is|are|was|were)\b",
    re.I,
)
# Common nouns that end in -ing: a sentence opening on one has its subject ("Ceiling lamps hang overhead.").
_ING_NOUNS = (
    "awning", "bedding", "building", "ceiling", "clothing", "earring", "evening", "icing", "king", "landing",
    "lightning", "morning", "offspring", "painting", "pudding", "railing", "ring", "sibling", "siding", "spring",
    "string", "thing", "viking", "wedding", "wing",
)  # fmt: skip
# Sentence opening on a participle with no subject: "Smiling at the camera."
_GERUND_START = re.compile(
    r"^(?!(?i:" + "|".join(_ING_NOUNS) + r")\b)[A-Z]?[a-z]+ing\b(?![^.]*\b(?:is|are|was|were)\b)"
)
# Person nouns that head a phrase. In a list fragment with no function word,
# one of these followed by more words means a missing comma: "man beard",
# "woman geisha kimono", "army soldier horse officer man" (#86).
_PERSON_NOUNS: frozenset[str] = frozenset(
    {
        "man",
        "men",
        "woman",
        "women",
        "girl",
        "girls",
        "boy",
        "boys",
        "person",
        "people",
        "child",
        "children",
        "kid",
        "kids",
        "lady",
        "gentleman",
        "baby",
        "toddler",
        "teenager",
        "soldier",
        "soldiers",
        "officer",
        "couple",
    }
)
# Compounds where a person noun legitimately modifies the next word.
_PERSON_COMPOUNDS: frozenset[str] = frozenset({"man bun", "girl scout", "boy scout", "boy band", "girl group"})
# A run of this many bare words with no function word is a list missing its commas.
_MAX_BARE_RUN = 4
# Transitive participles that cannot end a list fragment: "woman wearing", "man holding".
_DANGLING_PARTICIPLES: frozenset[str] = frozenset(
    {
        "wearing",
        "holding",
        "carrying",
        "wielding",
        "featuring",
        "depicting",
        "showing",
        "using",
        "riding",
        "wears",
        "holds",
        "carries",
        "dressed",
    }
)
_REPEATED_WORD = re.compile(r"\b(\w+)(?:\s+\1\b)+", re.I)
# Candidate sentence ends: terminal punctuation (plus any closing quote/bracket)
# before whitespace, or a line break. :func:`split_sentences` vets each one.
_SENTENCE_END = re.compile(r"[.!?;][\"'\u201d\u2019)\]]*(?=\s|$)|\n+")
# A full stop after an initial or a title is not a sentence end: "J.T. GUARDS", "Dr. Smith".
_ABBREVIATION = re.compile(r"(?:^|[\s.(\"'\u201c])(?:[A-Z]|Mr|Mrs|Ms|Dr|St|Jr|Sr|Mt)\.$")
_CLOSERS = "\"'\u201d\u2019)]"
_WORD = re.compile(r"[a-z0-9][a-z0-9'+-]*")


def split_sentences(text: str, *, semicolons: bool = False) -> list[str]:
    """Split *text* into sentences, keeping each one's terminal punctuation.

    Unlike a bare ``(?<=[.!?])\\s+`` split this does not break after an
    initial or title (``"J.T. GUARDS."``, ``Dr. Smith``) or inside an open
    double quote, and it ends a sentence after a closing quote
    (``... the text "J.T. GUARDS." The photograph ...``). With *semicolons*
    a ``;`` also ends a sentence. Line breaks always do.
    """
    sentences: list[str] = []
    start = 0
    for match in _SENTENCE_END.finditer(text):
        mark = match.group(0)
        if mark[0] != "\n":
            if mark[0] == ";" and not semicolons:
                continue
            chunk = text[start : match.end()]
            if mark[0] == "." and _ABBREVIATION.search(text[start : match.start() + 1]):
                continue
            rest = text[match.end() :]
            if (chunk.count('"') % 2 and '"' in rest) or (
                chunk.count("\u201c") > chunk.count("\u201d") and "\u201d" in rest
            ):
                continue  # inside a quotation (one that closes: a stray 12" inch mark is not)
        piece = text[start : match.end()].strip()
        if piece:
            sentences.append(piece)
        start = match.end()
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def end_sentence(body: str) -> str:
    """Return *body* with a full stop, unless it already ends ``.`` / ``?`` / ``."`` / ``?)`` style.

    An empty or whitespace-only *body* is returned unchanged rather than as ``"."``.
    """
    if not body.strip():
        return body
    stripped = body.rstrip()  # trailing whitespace hides an existing terminator: "A cat sat. " is ended
    if stripped.rstrip(_CLOSERS)[-1:] in (".", "!", "?"):
        return body
    return stripped + "."


def _words(text: str) -> list[str]:
    """Lower-cased word tokens (underscored tags split into words)."""
    return _WORD.findall(text.lower().replace("_", " "))


def _grounded(word: str, vocabulary: frozenset[str] | set[str]) -> bool:
    """True when *word*, or its singular ("dresses" -> "dress", "berries" -> "berry"), is in *vocabulary*."""
    candidates = [word]
    if word.endswith("s"):
        candidates.append(word[:-1])
    if word.endswith("es"):
        candidates.append(word[:-2])
    if word.endswith("ies"):
        candidates.append(word[:-3] + "y")
    return any(c in vocabulary for c in candidates)


def _list_fragment_problem(fragment: str) -> str | None:
    """Describe what is wrong with one list fragment beyond what repair fixes, or ``None``.

    Catches the two shapes a small rewriter produces when it ignores the list
    format (#86): several nouns run together with spaces instead of commas
    ("man beard officer soldier"), and a fragment cut off after a transitive
    participle ("woman wearing").
    """
    words = _words(fragment)
    if len(words) < 2:
        return None
    if words[-1] in _DANGLING_PARTICIPLES:
        return f"dangling fragment (ends on {words[-1]!r}): {fragment!r}"
    if any(w in _TRAILING_FUNCTION_WORDS for w in words):
        return None  # a phrase with grammar ("man in a suit", "woman holding a cup")
    joined = " ".join(words)
    # A person noun followed by a participle is a phrase ("woman smiling"); by a noun, a run-on.
    person_not_head = any(
        w in _PERSON_NOUNS and not words[i + 1].endswith("ing") and f"{w} {words[i + 1]}" not in _PERSON_COMPOUNDS
        for i, w in enumerate(words[:-1])
    )
    if person_not_head or len(words) > _MAX_BARE_RUN:
        return f"separate items with commas, not spaces: {joined!r}"
    return None


def clean_prose(prose: str) -> tuple[str, list[str]]:
    """Normalise raw model prose before it is split into clauses.

    Strips markdown (bold, headings, bullets, ``Label:`` prefixes) and hedging
    ("appears to be" -> "is", drops "possibly"). Returns ``(text, notes)``.
    """
    notes: list[str] = []
    # Per line, so a bullet, heading or label line is known for what it was once its marker is gone.
    lines: list[tuple[str, bool]] = []
    for raw in prose.splitlines():
        structured = bool(_STRUCTURED_LINE.match(raw) or _LABEL.match(raw))
        line = raw
        for pattern, repl in _MARKDOWN:
            line = pattern.sub(repl, line)
        if line != raw:
            notes.append("markdown")
        if line.strip():
            lines.append((line.strip(), structured))
    text = _join_lines(lines)
    for pattern, repl in _HEDGES:
        new = pattern.sub(repl, text)
        if new != text:
            notes.append("hedge")
            text = new
    text = re.sub(r"\s+", " ", text).strip()
    new = _OPENER.sub(r"\1", text)
    if new != text:
        notes.append("opener")
        text = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), new)
    return text, sorted(set(notes))


# A line that was a bullet, a numbered item or a heading before its marker was stripped.
_STRUCTURED_LINE = re.compile(r"^\s*(?:[-*•]|\d+[.)]|#{1,6})\s+")
# A line that already ends a sentence, a closing quote or bracket after the stop included: '"hi."', "(red)."
_ENDS_SENTENCE = re.compile(r"[.!?][\"'”’)\]]*$")


def _join_lines(lines: list[tuple[str, bool]]) -> str:
    """Join ``(line, was_structured)`` pairs into one text.

    Bullet, heading and label lines become sentences, rather than one run-on line. A plain line that runs on
    into a plain line starting in lowercase was hard-wrapped and is joined with a space. A trailing ``:``,
    ``,`` or ``;`` ends a sentence as a full stop, not before one.
    """
    out: list[str] = []
    for index, (line, structured) in enumerate(lines):
        following = lines[index + 1] if index + 1 < len(lines) else None
        if _ENDS_SENTENCE.search(line):
            out.append(line)
        elif following and not structured and not following[1] and following[0][:1].islower():
            out.append(line)  # wrapped prose: the sentence continues on the next line
        else:
            out.append(line[:-1] + "." if line[-1] in ":,;" else f"{line}.")
    return " ".join(out)


def repair_fragment(fragment: str, *, standalone: bool = True, pronoun_lead: bool = True) -> str:
    """Repair one list fragment; return ``""`` when nothing usable is left.

    Strips trailing function words ("holding a" -> "holding"), collapses
    repeated words, and drops pronoun-only or single-function-word leftovers.
    When *standalone* (the fragment stands alone in a tag list) it also strips
    leading connectives ("and wearing a hat" -> "wearing a hat") and pronoun
    lead-ins ("she is wearing a robe" -> "wearing a robe"); inside a sentence
    those carry the grammar and are kept. *pronoun_lead* (default on) can
    disable the pronoun rewrite for sentence-initial clauses, where the
    pronoun is the subject.
    """
    text = re.sub(r"\s+", " ", fragment).strip(" ,.;:-")
    text = _REPEATED_WORD.sub(r"\1", text)
    previous = None
    while previous != text:
        previous = text
        if standalone:
            text = _LEADING_CONNECTIVES.sub("", text)
            if pronoun_lead and not _SECOND_PREDICATE.search(text):
                for pattern, repl in _PRONOUN_LEAD:
                    text = pattern.sub(repl, text)
        words = text.split()
        while words and words[-1].lower().strip(",.;:") in _TRAILING_FUNCTION_WORDS:
            words.pop()
        text = " ".join(words).strip(" ,.;:-")
    if not text or _PRONOUN_ONLY.match(text):
        return ""
    if all(w in _TRAILING_FUNCTION_WORDS for w in _words(text)):
        return ""
    return text


def _repair_sentence(sentence: str) -> str:
    """Repair one prose sentence; ``""`` if it is an orphan."""
    body = sentence.strip()
    if body.rstrip(_CLOSERS) == body or body.rstrip(_CLOSERS)[-1:] not in (".", "!", "?"):
        body = body.rstrip(".!?;,: ")  # a quoted "... GUARDS." keeps its own full stop
    clauses = [repair_fragment(c, standalone=i == 0, pronoun_lead=False) for i, c in enumerate(body.split(","))]
    body = ", ".join(c for c in clauses if c)
    if not body:
        return ""
    if len(body.split()) < 3 and not re.search(r"\b\w+(?:s|ed|ing)\b", body):
        return ""  # "She", "A woman" — no predicate left
    return end_sentence(body[0].upper() + body[1:])


def _split_trigger(text: str, trigger_word: str) -> tuple[str, str]:
    """Separate a leading ``trigger, `` prefix so repairs never touch it."""
    tw = trigger_word.strip()
    # Only a whole word: trigger "art" must not split "artistic portrait" into "art" + "istic portrait".
    if tw and text.startswith(tw) and (len(text) == len(tw) or text[len(tw)] in " ,"):
        return tw, text[len(tw) :].lstrip(" ,")
    return "", text


def _join(trigger: str, body: str) -> str:
    """Re-attach the trigger word."""
    if not trigger:
        return body
    return f"{trigger}, {body}" if body else trigger


def repair_caption(text: str, kind: str = "list", *, trigger_word: str = "") -> tuple[str, list[str]]:
    """Repair an assembled caption. Returns ``(caption, notes)``.

    ``kind="list"`` repairs each comma-separated fragment and de-duplicates
    (``red_dress`` and ``red dress`` count as one; a fragment wholly contained
    in a longer one is dropped). ``kind="prose"`` repairs each sentence, drops
    orphans, and replaces a leading ``She``/``He`` whose antecedent was
    removed with ``The woman``/``The man``.
    """
    trigger, body = _split_trigger(text, trigger_word)
    notes: list[str] = []
    if kind == "prose":
        sentences = [_repair_sentence(s) for s in split_sentences(body) if s.strip()]
        kept: list[str] = []
        for sentence in sentences:
            if not sentence:
                continue
            if kept and _GERUND_START.match(sentence):
                # "...in a park. Smiling at the camera." -> "...in a park, smiling at the camera."
                kept[-1] = f"{kept[-1].rstrip('.')}, {sentence[0].lower()}{sentence[1:]}"
                notes.append("merged subjectless sentence")
                continue
            kept.append(sentence)
        if len(kept) + sum(n == "merged subjectless sentence" for n in notes) != len(sentences):
            notes.append("dropped orphan sentence")
        if kept and (m := _LEADING_PRONOUN.match(kept[0])):
            kept[0] = ("The woman " if m.group(1) == "She" else "The man ") + kept[0][m.end() :]
            notes.append("resolved leading pronoun")
        repaired = " ".join(kept)
    else:
        fragments = [repair_fragment(f) for f in body.split(",")]
        fragments = [f for f in fragments if f]
        keys = [" ".join(_words(f)) for f in fragments]
        kept_list: list[str] = []
        seen: set[str] = set()
        for frag, key in zip(fragments, keys, strict=True):
            if key in seen:
                continue
            # Drop "dress" when "red dress" is also present. Only tag-sized
            # fragments absorb: a prose clause mentioning "kitchen" must not
            # swallow the "kitchen" tag.
            if any(
                other != key and len(other.split()) <= 3 and re.search(rf"\b{re.escape(key)}\b", other)
                for other in keys
            ):
                continue
            seen.add(key)
            kept_list.append(frag)
        repaired = ", ".join(kept_list)
    if repaired != body:
        notes.append(f"repaired {kind} caption")
    return _join(trigger, repaired), notes


def check_caption(
    text: str,
    kind: str = "list",
    *,
    trigger_word: str = "",
    forbidden_words: frozenset[str] = frozenset(),
    token_budget: int | None = None,
    target_backend: str | None = None,
    allowed_vocabulary: frozenset[str] | None = None,
    max_novel_ratio: float = 0.25,
) -> list[str]:
    """Return a list of problems with *text* (empty means it passes).

    Structural checks (always): disjointed fragments that
    :func:`repair_caption` would change, leftover markdown or hedging.
    Optional checks: *trigger_word* must lead; none of *forbidden_words*
    (e.g. identity hints in a training caption) may appear; the estimated
    token count must fit *token_budget*; and, when *allowed_vocabulary* is
    given, at most *max_novel_ratio* of content words may be absent from it —
    the hallucination guard for LLM rewrites.
    """
    from argus_lens.assembly.token_budget import estimate_tokens

    problems: list[str] = []
    trigger, body = _split_trigger(text, trigger_word)
    if trigger_word.strip() and not trigger:
        problems.append(f"does not start with trigger word {trigger_word!r}")
    if not body.strip():
        problems.append("empty caption")
        return problems
    repaired, _ = repair_caption(body, kind)
    if repaired != body.strip():
        problems.append(f"disjointed fragments (repair would give: {repaired!r})")
    if any(p.search(body) for p, _ in _MARKDOWN[:2]) or re.search(r"^\s*[-*]\s", body, re.M):
        problems.append("contains markdown")
    if any(p.search(body) for p, _ in _HEDGES):
        problems.append("contains hedging")
    if kind == "list":
        bad = [f.strip() for f in body.split(",") if _SUBJECTLESS_PREDICATE.match(f.strip())]
        if bad:
            problems.append(f"fragment missing its subject: {bad[0]!r}")
        fragment_problems = [p for f in body.split(",") if (p := _list_fragment_problem(f.strip()))]
        if fragment_problems:
            problems.append(fragment_problems[0])
    else:
        sentences = split_sentences(body.strip())
        bad = [s for s in sentences[1:] if _GERUND_START.match(s)]
        if sentences and _GERUND_START.match(sentences[0]):
            bad.insert(0, sentences[0])
        if bad:
            problems.append(f"sentence missing its subject: {bad[0]!r}")
    words = _words(body)
    lowered = " " + " ".join(words) + " "
    leaked = sorted(w for w in forbidden_words if f" {w.replace('_', ' ')} " in lowered)
    if leaked:
        problems.append(f"contains suppressed terms: {', '.join(leaked)}")
    if token_budget is not None and estimate_tokens(text, target_backend) > token_budget:
        problems.append(f"over token budget ({estimate_tokens(text, target_backend)} > {token_budget})")
    if allowed_vocabulary is not None:
        content = [w for w in words if w not in _TRAILING_FUNCTION_WORDS and len(w) > 2]
        novel = sorted({w for w in content if not _grounded(w, allowed_vocabulary)})
        if content and len(novel) / len(set(content)) > max_novel_ratio:
            problems.append(f"too many words not grounded in the inputs: {', '.join(novel[:10])}")
    return problems
