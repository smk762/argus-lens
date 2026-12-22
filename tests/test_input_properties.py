"""Property tests for input lens does not control (#265): the inline image of a ``/v1`` request, the reply of an
OpenAI-compatible server, and the prose and transcriptions the text-claim check reads.

Example tests pin the cases someone thought of; these generate the rest. Where an exact answer is known (the bytes
behind a ``data:`` URI, the text of a well-formed reply) the property is that answer; elsewhere it is what must hold
for any input: only the documented error, never both verdicts, nothing but whole sentences removed.
"""

from __future__ import annotations

import base64
import functools
import re
from typing import Any
from unittest import mock

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from argus_lens.backends.openai_compat import _extract_content
from argus_lens.reconcile.text_claims import detect_text_claims, drop_text_claim, is_confirmed, is_contradicted

any_text = st.text(st.characters(codec="utf-8", exclude_categories=["Cs"]), max_size=200)
WHITESPACE = st.text(" \t\r\n\x0b\x0c", max_size=3)


def recased(word: str) -> st.SearchStrategy[str]:
    """*word* (ASCII only, so case mapping is one-to-one) in every mix of upper and lower case."""
    if not word.isascii():
        raise ValueError(f"recased() requires an ASCII word (got {word!r})")
    return st.lists(st.booleans(), min_size=len(word), max_size=len(word)).map(
        lambda ups: "".join(c.upper() if up else c.lower() for c, up in zip(word, ups, strict=True))
    )


def test_recased_rejects_non_ascii_words() -> None:
    """Non-ASCII characters whose case mapping expands length (e.g. ß, İ) are refused."""
    for word in ("ß", "İ"):
        with pytest.raises(ValueError, match="ASCII"):
            recased(word)


# ── inline images (/v1 chat completions) ────────────────────────────────────


def _compat() -> Any:
    """The ``/v1`` module, or skip: it needs the ``server`` extra."""
    pytest.importorskip("fastapi")
    import argus_lens.openai_compat as compat

    return compat


def _refusal(exc: BaseException) -> tuple[int, str]:
    """The (status, code) of the OpenAI-shaped error *exc*; fails on any other exception or envelope."""
    from fastapi import HTTPException

    assert isinstance(exc, HTTPException), f"not an HTTPException: {exc!r}"
    error = exc.detail["error"]
    assert error["type"] == "invalid_request_error" and error["message"] and error["param"] == "messages"
    return exc.status_code, error["code"]


@st.composite
def data_uris(draw: st.DrawFn, payload: bytes) -> str:
    """A ``data:image/*;base64,`` URI of *payload*: any letter case, optional parameters, whitespace in the base64."""
    b64 = base64.b64encode(payload).decode()
    for at in sorted(draw(st.lists(st.integers(0, len(b64)), max_size=6)), reverse=True):
        b64 = b64[:at] + draw(WHITESPACE) + b64[at:]
    subtype = draw(st.sampled_from(["png", "jpeg", "webp", "svg+xml", "x-icon", "PNG", ""]))
    extra = draw(st.sampled_from(["", ";charset=utf-8", ";name=a.png", "; q=1 "]))
    pad = st.sampled_from(["", " "])
    return (
        f"{draw(WHITESPACE)}{draw(recased('data'))}:{draw(pad)}{draw(recased('image'))}/{subtype}{draw(pad)}{extra}"
        f";{draw(pad)}{draw(recased('base64'))}{draw(pad)},{b64}{draw(WHITESPACE)}"
    )


remote_urls = st.builds("{}{}:{}".format, WHITESPACE, st.one_of(recased("http"), recased("https")), any_text)
# What a request can carry before its image: text parts, and image parts with no URL in them.
image_free_parts = st.lists(
    st.one_of(
        st.builds(lambda text: {"type": "text", "image_url": None, "text": text}, any_text),
        st.builds(lambda url: {"type": "image_url", "image_url": {"url": url, "detail": "auto"}}, WHITESPACE),
        st.just({"type": "image_url", "image_url": None, "text": None}),
        st.just({"type": "image_url"}),
    ),
    max_size=3,
)
loose_urls = st.one_of(
    any_text,
    remote_urls,
    st.binary(max_size=40).flatmap(data_uris),
    # A data: URI with a piece missing, repeated or out of place.
    st.lists(
        st.sampled_from(["data", "DATA", ":", "image/png", "text/plain", ";", "base64", ",", "QUJD", "=", "é", " ", "/"]),
        max_size=8,
    ).map("".join),
)  # fmt: skip
content_lists = st.lists(
    st.one_of(
        st.just({"type": "text", "text": "describe this"}),
        st.builds(lambda kind, url: {"type": kind, "image_url": {"url": url}}, st.sampled_from(["image_url", "text"]), loose_urls),
        st.builds(lambda url, text: {"type": "image_url", "image_url": {"url": url, "detail": "low"}, "text": text}, loose_urls, st.none() | any_text),
        st.just({"type": "image_url", "image_url": None}),
        st.just({"type": "image_url", "image_url": {"url": None}}),
    ),
    max_size=4,
)  # fmt: skip


@given(content_lists)
@example([{"type": "image_url", "image_url": {"url": "data:image/png;base64,é"}}])
@example([{"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJ"}}])
@example([{"type": "image_url", "image_url": {"url": "DATA:IMAGE/PNG;BASE64,"}}])
def test_an_inline_image_is_bytes_or_the_openai_shaped_refusal(content: list[dict[str, Any]]) -> None:
    """Any content list gives bytes, or an ``HTTPException`` in the OpenAI envelope with status 400 or 413."""
    compat = _compat()
    try:
        got = compat._extract_image_bytes(content)
    except Exception as exc:  # the property is which exception: _refusal fails on any other
        status, _code = _refusal(exc)
        assert status in (400, 413)
        return
    assert isinstance(got, bytes)
    if not any(p.get("type") == "image_url" and ((p.get("image_url") or {}).get("url") or "").strip() for p in content):
        assert got == b"", "no image part, so no image"


@given(before=image_free_parts, payload=st.binary(min_size=1, max_size=300), data=st.data())
@example(before=[], payload=b"\x00", data=None)
def test_an_inline_image_round_trips_through_a_data_uri(before: list[dict], payload: bytes, data: Any) -> None:
    """Non-empty bytes come back exactly, whatever the URI's letter case, parameters or base64 line-wrapping.

    The issue says "any bytes"; an empty payload is refused by design (a 400: there is no image in it).
    """
    compat = _compat()
    uri = data.draw(data_uris(payload)) if data else "data:image/png;base64," + base64.b64encode(payload).decode()
    content = [*before, {"type": "image_url", "image_url": {"url": uri}}]
    assert compat._extract_image_bytes(content) == payload


@given(payload=st.binary(min_size=1, max_size=120), data=st.data())
def test_an_inline_image_over_the_cap_is_413(payload: bytes, data: Any) -> None:
    """Bytes up to the decoded cap round-trip; past it the answer is 413.

    The character budget rounds the cap up to a whole base64 group, so a payload in ``(cap, whole_groups]``
    still fits that budget. It is refused on the decoded size. Only a payload past the character budget is
    refused before a decoded copy is allocated.
    """
    compat = _compat()
    cap = data.draw(st.integers(1, len(payload) + 6), label="cap")
    part = {"type": "image_url", "image_url": {"url": data.draw(data_uris(payload))}}
    whole_groups = 3 * ((cap + 2) // 3)  # the character budget, which counts in groups of 3 bytes
    with (
        mock.patch.object(compat, "MAX_IMAGE_BYTES", cap),
        mock.patch.object(compat, "_MAX_B64_CHARS", 4 * ((cap + 2) // 3)),
        mock.patch.object(compat.base64, "b64decode", wraps=base64.b64decode) as decode,
    ):
        if len(payload) <= cap:
            assert compat._extract_image_bytes([part]) == payload
            return
        with pytest.raises(Exception) as refused:  # noqa: B017 - _refusal checks the type and the envelope
            compat._extract_image_bytes([part])
        assert _refusal(refused.value) == (413, "image_too_large")
        if len(payload) > whole_groups:
            assert not decode.called, "an oversized image is refused before its decoded copy is allocated"


@given(before=image_free_parts, url=remote_urls, after=content_lists)
@example(before=[], url="HtTpS://169.254.169.254/latest", after=[])
@example(before=[], url="\thttp:", after=[])
def test_a_remote_image_url_is_always_a_400(before: list[dict], url: str, after: list[dict]) -> None:
    """An ``http(s)`` URL as the request's image is a 400 in any letter case, whatever follows it.

    The first image part decides: a part after an inline image is never read, so "always" is about that one.
    """
    compat = _compat()
    with pytest.raises(Exception) as refused:  # noqa: B017 - _refusal checks the type and the envelope
        compat._extract_image_bytes([*before, {"type": "image_url", "image_url": {"url": url}}, *after])
    assert _refusal(refused.value) == (400, "remote_url_not_supported")


# ── chat replies (the OpenAI-compatible backend) ────────────────────────────

REPLY_KEYS = st.sampled_from(["choices", "message", "content", "text", "type", "reasoning", "finish_reason", "x"])
scalars = (
    st.none() | st.booleans() | st.integers() | st.floats() | st.text(max_size=8) | st.sampled_from(["length", " ", ""])
)
json_values = st.recursive(
    scalars, lambda kids: st.lists(kids, max_size=4) | st.dictionaries(REPLY_KEYS, kids, max_size=5), max_leaves=12
)
content_parts = st.lists(
    st.one_of(
        st.builds(lambda text: {"type": "text", "text": text}, any_text),
        st.just({"type": "image", "text": None}),
        st.just({"type": "refusal"}),
        json_values,
    ),
    max_size=4,
)
# A body of the right outer shape, so the generator spends its examples on what a server can vary.
shaped_replies = st.builds(
    lambda content, extra, more: {"choices": [{"message": {"content": content, **extra}, **extra}, *more]},
    st.one_of(any_text, content_parts, json_values),
    st.dictionaries(st.sampled_from(["reasoning", "finish_reason", "role"]), scalars, max_size=3),
    st.lists(json_values, max_size=2),
)


@given(st.one_of(json_values, shaped_replies))
@example({"choices": [{"message": None}]})
@example({"choices": {"0": {"message": {"content": "x"}}}})
@example({"choices": "ab"})
@example({"choices": [{"message": {"content": [{"text": None}, "x", 1]}}]})
def test_a_chat_reply_is_caption_text_or_a_runtime_error(body: Any) -> None:
    """Any JSON body gives a non-empty stripped string or ``RuntimeError``: never another exception, never ``""``."""
    try:
        got = _extract_content(body)
    except RuntimeError:
        return
    assert isinstance(got, str) and got and got == got.strip()


@given(content=st.one_of(any_text, content_parts), finish=st.sampled_from([None, "stop", "length"]))
def test_a_well_formed_chat_reply_gives_exactly_its_text(content: Any, finish: str | None) -> None:
    """String content comes back stripped; list content is its parts' string texts joined; no text is an error."""
    if isinstance(content, str):
        want = content.strip()
    else:
        texts = (part.get("text") for part in content if isinstance(part, dict))
        want = "".join(text for text in texts if isinstance(text, str)).strip()
    body = {"choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": finish}]}
    if not want:
        with pytest.raises(RuntimeError):
            _extract_content(body)
        return
    assert _extract_content(body) == want


# ── text claims (names and quoted text checked against a transcription) ─────

# Words that reach the detector's branches: titles, reading verbs, written material, abbreviations, quotes.
CLAIM_WORD_LIST = [
    "Professor", "Dr.", "Prof.", "King", "Henrik", "Henri", "Bohr", "Bohr.", "Becquerel", "BECQ", "UEREL", "Xu.",
    "Smith", "Smith's", "Jr.", "St.", "N.Y.", "U.S.A.", "Ph.D.", "PUBLIC", "LIBRARY", "Café", "Cafe", "Bohemia",
    "signed by", "reads", "titled", "the name of", "awarded to", "diploma", "sign", "poster", "page",
    '"EXIT"', "“Café Bohemia”", "'N.Y. PUBLIC LIBRARY'", '"', "“", "”", "'", "EXIT", "Exit", "exiting", "exit.",
    "The", "the", "His", "A", "a", "of", "and", "cat", "cat.", "72804", "72801-H", "Paul", "Paulson", "Al", "Ma",
    ".", "!", "?", ",", "\n\n", "\t", "İ", "ß", "é", "é",
]  # fmt: skip
CLAIM_WORDS = st.sampled_from(CLAIM_WORD_LIST)
worded = st.lists(CLAIM_WORDS, max_size=14).map(" ".join)
prose_texts = st.one_of(worded, any_text, st.builds("{} {} {}".format, worded, any_text, worded))
short_texts = st.one_of(st.lists(CLAIM_WORDS, max_size=5).map(" ".join), st.text(max_size=20))


@given(prose_texts)
@example('A sign reads "EXIT". The Exit is “exit”.')
@example("The diploma names Professor Henrik Bohr. Gold frame.")
def test_detecting_text_claims_never_raises_and_never_repeats_a_claim(prose: str) -> None:
    """Any prose gives a list of non-empty claims, none repeated in another case and none inside another."""
    claims = detect_text_claims(prose)
    assert all(isinstance(c, str) and c.strip() for c in claims)
    assert len({c.casefold() for c in claims}) == len(claims)
    # Inside means on word boundaries, in any case: "Ann" is not inside "Joanne".
    inside = [
        (inner, outer)
        for inner in claims
        for outer in claims
        if inner is not outer and re.search(rf"(?<!\w){re.escape(inner)}(?!\w)", outer, re.IGNORECASE)
    ]
    assert not inside


QUOTE_FREE = [word for word in CLAIM_WORD_LIST if not set(word) & set("\"“”'‘’")]
unquoted = st.lists(st.sampled_from(QUOTE_FREE), max_size=6).map(" ".join)
QUOTES = st.sampled_from([('"', '"'), ("“", "”")])


@given(
    quoted=st.sampled_from(["EXIT", "Café Bohemia", "N.Y. PUBLIC LIBRARY", "72804 H"]),
    spellings=st.lists(st.sampled_from([str, str.upper, str.lower, str.title]), min_size=1, max_size=3),
    around=st.lists(unquoted, min_size=4, max_size=4),
    quotes=QUOTES,
)
@example(
    quoted="EXIT", spellings=[str, str.title, str.lower], around=["A sign reads", ". The", "is", "."], quotes=('"', '"')
)
def test_quoted_text_is_claimed_once_however_often_it_is_spelled(
    quoted: str, spellings: list[Any], around: list[str], quotes: tuple[str, str]
) -> None:
    """Text the prose quotes is a claim (or part of one), and its other letter cases add no second claim."""
    stated = [f"{quotes[0]}{spelling(quoted)}{quotes[1]}" for spelling in spellings]
    prose = " ".join(piece for pair in zip(around, [*stated, "", "", ""], strict=False) for piece in pair)
    claims = detect_text_claims(prose)
    assert any(quoted.casefold() in claim.casefold() for claim in claims), (prose, claims)
    assert len({claim.casefold() for claim in claims}) == len(claims), (prose, claims)


@given(claim=short_texts, transcript=prose_texts)
@example(claim="Professor", transcript="PROFESSOR")
@example(claim="", transcript="")
@example(claim="Professor Henrik Bohr", transcript="Henri Becquerel")
def test_a_claim_is_never_both_confirmed_and_contradicted(claim: str, transcript: str) -> None:
    """For any claim and transcription neither check raises, and at most one of them says yes."""
    confirmed, contradicted = is_confirmed(claim, transcript), is_contradicted(claim, transcript)
    assert isinstance(confirmed, bool) and isinstance(contradicted, bool)
    assert not (confirmed and contradicted)


@given(claim=short_texts, blank=st.text(" \t\n.,;:!?-'\"", max_size=6))
def test_a_transcription_with_nothing_read_decides_nothing(claim: str, blank: str) -> None:
    """Only a contradicting transcription drops a claim (ADR 0006): one with no words confirms and contradicts none."""
    assert not is_confirmed(claim, blank)
    assert not is_contradicted(claim, blank)


@given(claim=short_texts, spelling=st.sampled_from([str, str.upper, str.lower, str.title]), more=prose_texts)
@example(claim="N.Y. PUBLIC LIBRARY", spelling=str, more="N.Y.PUBLIC")
def test_reading_more_text_never_unconfirms_a_claim(claim: str, spelling: Any, more: str) -> None:
    """A claim the transcription confirms stays confirmed when the reader also read other lines around it."""
    transcript = spelling(claim)
    if is_confirmed(claim, transcript):
        assert is_confirmed(claim, f"{transcript}\n{more}")
        assert is_confirmed(claim, f"{more}\n{transcript}")


def _is_kept_sentences(result: str, sentences: tuple[str, ...]) -> bool:
    """Whether *result* is one or more of *sentences*, in order, with whitespace (and only that) between them.

    Whitespace that a sentence already carries counts as the gap, so ``"A" + " B"`` and ``"A " + "B"`` are kept.
    Stripping the gap first would eat that whitespace and reject both. A gap that is not whitespace, or
    whitespace left after the last sentence, is not a sentence and is refused.
    """

    @functools.cache
    def from_here(at: int, i: int, prev_has_ws: bool) -> bool:
        """Whether ``result[at:]`` is some of sentences ``i`` onwards (or nothing at all)."""
        if at == len(result):
            return True
        if i == len(sentences):
            return False  # text left over that is no sentence, including trailing whitespace
        if from_here(at, i + 1, prev_has_ws):
            return True  # this sentence was not kept; a later one may be
        sentence = sentences[i]
        if not sentence:
            return False
        pos = at
        while pos < len(result) and result[pos].isspace():
            pos += 1
        starts = [start for start in (at, pos) if result.startswith(sentence, start)]
        for start in dict.fromkeys(starts):
            gap = result[at:start]
            if gap and not gap.isspace():
                continue
            if not gap and not prev_has_ws and not sentence[0].isspace():
                continue  # two sentences run together, and neither carries the whitespace
            if from_here(start + len(sentence), i + 1, sentence[-1].isspace()):
                return True
        return False

    return any(
        result.startswith(first) and from_here(len(first), i + 1, first[-1].isspace())
        for i, first in enumerate(sentences)
        if first
    )


def test_kept_sentences_keep_whitespace_a_sentence_already_carries() -> None:
    """A sentence's own leading or trailing whitespace is the gap; stripping it first rejects a real match."""
    assert _is_kept_sentences("A B", ("A", " B"))
    assert _is_kept_sentences("A B", ("A ", "B"))
    assert _is_kept_sentences("A B", ("A", "B"))
    assert not _is_kept_sentences("AB", ("A", "B"))
    assert not _is_kept_sentences("A B ", ("A", "B"))


@given(prose=prose_texts, data=st.data())
@example(prose='John Smith Jr. The "EXIT" sign. Big cat.', data=None)
@example(prose='The door. A sign reads "EXIT".\n\nA cat. "EXIT" again.', data=None)
@example(prose='A sign reads "EXIT".', data=None)
def test_dropping_a_claim_removes_whole_sentences_and_never_all_of_them(prose: str, data: Any) -> None:
    """The result is the prose itself, or one or more of its sentences in their order and nothing else.

    The sentences are the prose's own: what is left is not split again, since a cut can join an abbreviation's dot
    to the next sentence ("Jr. Big cat."), which is why this compares text and not a second sentence count.
    """
    from argus_lens.reconcile.text_claims import _sentences

    claims = detect_text_claims(prose)
    claim = data.draw(st.one_of(st.sampled_from(claims), short_texts) if claims else short_texts) if data else "EXIT"
    got = drop_text_claim(prose, claim)
    if got == prose:
        return
    sentences = tuple(prose[start:end].strip() for start, end in _sentences(prose))
    assert got.strip(), "a claim never empties the prose"
    assert len(got) < len(prose)
    assert _is_kept_sentences(got, sentences), f"{got!r} is not sentences of {prose!r}"
