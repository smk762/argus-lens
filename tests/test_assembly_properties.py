"""Property tests for what assembly keeps and what it reports as removed (#265): the redundancy filter, the
category variants, fragment de-duplication and the token budget.

``removed_phrases`` is how a caller sees what a caption lost, so the property throughout is an account that
balances: every fragment that went in is either in the caption or in the removed list, once.
"""

from __future__ import annotations

from collections import Counter

from hypothesis import example, given
from hypothesis import strategies as st

from argus_lens.assembly.filtering import (
    _split_prose_sentences,
    dedupe_fragments,
    filter_redundant_clauses_detailed,
    with_trigger,
)
from argus_lens.assembly.token_budget import caption_tokens, estimate_tokens, try_add_fragment
from argus_lens.assembly.variants import _variant_limits, assemble_variant
from argus_lens.types import DEFAULT_CATEGORIES

any_text = st.text(st.characters(codec="utf-8", exclude_categories=["Cs"]), max_size=200)

# ── the redundancy filter ───────────────────────────────────────────────────

# Content words a tag can match (with the stems the filter tries), and words that carry no content.
CLAUSE_WORDS = st.sampled_from(
    ["red", "dress", "dresses", "woman", "standing", "stand", "smiling", "smiled", "beach", "sunset", "long", "hair",
     "the", "it", "is", "a", "of", "x", "Red", "BEACH", "café", "wooden", "door"]
)  # fmt: skip
clauses = st.lists(CLAUSE_WORDS, min_size=1, max_size=6).map(" ".join) | st.builds(
    "{}, {}".format, CLAUSE_WORDS, CLAUSE_WORDS
)
SEPARATORS = st.sampled_from([". ", "! ", "? ", "; ", ";", ".\n", "!  "])
tag_lists = st.lists(
    st.sampled_from(["red dress", "dress", "long_hair", "smile", "standing", "beach", "1girl", "sunsets", "door"]),
    max_size=5,
).map(", ".join)
thresholds = st.sampled_from([0.0, 0.25, 0.5, 0.75, 1.0, 1.5])


@st.composite
def descriptions(draw: st.DrawFn) -> tuple[str, list[str]]:
    """A description and the clauses it was written from (a clause keeps its own "!" or "?", never a full stop)."""
    parts = draw(st.lists(clauses, max_size=6))
    text, written = "", []
    for i, part in enumerate(parts):
        end = draw(SEPARATORS if i < len(parts) - 1 else st.sampled_from(["", ".", "!", "?"]))
        text += part + end
        written.append(part + end[:1].strip(".; "))
    return text, written


def _in_order(part: list[str], whole: list[str]) -> bool:
    """Whether *part* is *whole* with some items left out (same order, same repeats)."""
    left = iter(whole)
    return all(item in left for item in part)


def _is_one_verdict_each(kept: list[str], removed: list[str], written: list[str]) -> bool:
    """Each clause of *written* is the next of *kept* or of *removed*, and both lists are used up."""
    if len(kept) + len(removed) != len(written):
        return False
    # Track reachable `removed` indices at each step `wi`; `kept` index is always `wi - ri`.
    reachable = {0}
    for wi, item in enumerate(written):
        next_reachable: set[int] = set()
        for ri in reachable:
            ki = wi - ri
            if ki < len(kept) and kept[ki] == item:
                next_reachable.add(ri)
            if ri < len(removed) and removed[ri] == item:
                next_reachable.add(ri + 1)
        if not next_reachable:
            return False
        reachable = next_reachable
    return len(removed) in reachable


def test_is_one_verdict_each_handles_shared_items() -> None:
    """Interleaving check explores both choices when kept and removed share clause text."""
    assert _is_one_verdict_each(["a"], ["a", "b"], ["a", "b", "a"])
    assert _is_one_verdict_each(["a", "b"], ["a", "c"], ["a", "c", "a", "b"])
    assert _is_one_verdict_each([], [], [])
    assert not _is_one_verdict_each(["b", "a"], ["b", "a"], ["a", "b", "b", "a"])
    assert not _is_one_verdict_each(["a"], ["b"], ["a"])


@given(described=descriptions(), tags=tag_lists, threshold=thresholds)
@example(described=("it is. red dress", ["it is", "red dress"]), tags="", threshold=0.5)
@example(described=("it is. red dress", ["it is", "red dress"]), tags="red dress", threshold=0.5)
@example(described=("red dress. red dress", ["red dress", "red dress"]), tags="red dress", threshold=0.5)
def test_the_redundancy_filter_accounts_for_every_clause(
    described: tuple[str, list[str]], tags: str, threshold: float
) -> None:
    """Kept plus removed is the description's clauses: each one once, in its order, none invented."""
    description, written = described
    kept, removed = filter_redundant_clauses_detailed(description, tags, threshold=threshold)
    assert Counter(kept) + Counter(removed) == Counter(written)
    # By occurrence, not by value: a repeated clause may be kept once and removed once, and both lists then
    # contain it. Each written clause is the next kept or the next removed, in order.
    assert _is_one_verdict_each(kept, removed, written)
    assert _in_order(kept, written) and _in_order(removed, written)


@given(description=any_text, tags=st.one_of(tag_lists, any_text), threshold=thresholds)
def test_the_redundancy_filter_loses_no_clause_of_any_text(description: str, tags: str, threshold: float) -> None:
    """For arbitrary text too: nothing raises, and kept plus removed is exactly what the text splits into."""
    kept, removed = filter_redundant_clauses_detailed(description, tags, threshold=threshold)
    written = _split_prose_sentences(description)
    assert Counter(kept) + Counter(removed) == Counter(written)
    assert _in_order(kept, written) and _in_order(removed, written)


@given(described=descriptions(), tags=tag_lists, low=thresholds, high=thresholds)
def test_a_higher_threshold_never_removes_more(
    described: tuple[str, list[str]], tags: str, low: float, high: float
) -> None:
    """The threshold is the overlap at which a clause counts as redundant: raising it only ever keeps more."""
    low, high = sorted((low, high))
    kept_low, _ = filter_redundant_clauses_detailed(described[0], tags, threshold=low)
    kept_high, _ = filter_redundant_clauses_detailed(described[0], tags, threshold=high)
    assert _in_order(kept_low, kept_high)


# ── category variants ───────────────────────────────────────────────────────

FRAGMENT_WORDS = st.sampled_from(["red", "dress", "long_hair", "1girl", "standing", "soft", "light", "at", "beach"])
fragments = st.lists(FRAGMENT_WORDS, min_size=1, max_size=7).map(" ".join)
buckets = st.dictionaries(st.sampled_from(DEFAULT_CATEGORIES), st.lists(fragments, max_size=14), max_size=6)
categories = st.sampled_from([*DEFAULT_CATEGORIES, "Pose Composition", "pose-composition", "nonsense", ""])
styles = st.sampled_from(["photo", "anime", "Anime", "other"])
triggers = st.sampled_from(["", "ohwx", "sks person", "  ohwx  "])


def _kept(caption: str, trigger_word: str) -> list[str]:
    """The fragments in *caption*, without the trigger word that leads it."""
    trigger = trigger_word.strip()
    if trigger:
        assert caption == trigger or caption.startswith(trigger + ", ")
        caption = caption[len(trigger) + 2 :]
    return caption.split(", ") if caption else []


@given(trigger=triggers, filled=buckets, category=categories, style=styles, pad_empty=st.booleans())
@example(trigger="ohwx", filled={"setting": ["at beach"]}, category="lighting", style="photo", pad_empty=False)
@example(trigger="", filled={"identity": ["red"] * 14}, category="identity", style="photo", pad_empty=True)
def test_a_variant_accounts_for_every_fragment(
    trigger: str, filled: dict[str, list[str]], category: str, style: str, pad_empty: bool
) -> None:
    """A variant's caption plus its removed list is every fragment of every bucket, once; nothing is invented.

    One case is different by design, so the issue's "kept plus removed is exactly the input" is not asserted for
    it: with ``pad_empty=False`` and the category's own bucket empty, the caption is the trigger word alone and
    nothing is reported removed (the category looks empty; the other buckets were never candidates).
    """
    caption, removed = assemble_variant(trigger, filled, category, style, pad_empty=pad_empty)
    kept = _kept(caption, trigger)
    own = next((name for name in DEFAULT_CATEGORIES if name == category.strip().lower().replace("-", "_").replace(" ", "_")), "identity")  # fmt: skip
    if not pad_empty and not filled.get(own):
        assert (caption, removed) == (trigger.strip(), [])
        return
    everything = [fragment for bucket in filled.values() for fragment in bucket]
    assert Counter(kept) + Counter(removed) == Counter(everything)
    if filled.get(own):
        assert kept[0] == filled[own][0], "the selected category leads its own variant"
    max_segments, max_words = _variant_limits(style, category)
    assert len(kept) <= max_segments
    assert len(kept) <= 1 or len(" ".join([trigger, *kept]).split()) <= max_words


# ── de-duplication ──────────────────────────────────────────────────────────

fragment_lists = st.lists(st.one_of(st.text("aAbB İıßẞ\t,", max_size=4), fragments, any_text), max_size=12)


@given(fragment_lists)
@example(["Red", "red ", " RED", "", "  ", "blue", "red"])
@example(["İ", "i̇", "ß", "ẞ"])
def test_dedupe_is_idempotent_and_keeps_the_first_of_each_in_order(items: list[str]) -> None:
    """De-duplicating twice changes nothing more; what is left is the first spelling of each fragment, in order."""
    once = dedupe_fragments(items)
    assert dedupe_fragments(once) == once
    assert _in_order(once, items)
    keys = [item.lower().strip() for item in once]
    assert len(set(keys)) == len(keys) and all(keys)
    assert set(keys) == {item.lower().strip() for item in items} - {""}, "no fragment is lost but a blank one"
    firsts = {}
    for item in items:
        firsts.setdefault(item.lower().strip(), item)
    assert once == [firsts[key] for key in keys]


# ── the token budget ────────────────────────────────────────────────────────

budget_fragments = st.one_of(
    fragments,
    st.lists(st.sampled_from(["a", "long_hair", "red,", ",", "_", " ", "\n", "", "café", "x_y_z"]), max_size=6).map(" ".join),
    st.text(max_size=12),
)  # fmt: skip
backends = st.sampled_from([None, "sdxl", "sd15", "flux", "sd3", " Flux ", "unknown"])
budget_triggers = st.sampled_from(["", "ohwx", "a_b, c", "  ", " sks person "])


@given(
    adds=st.lists(budget_fragments, max_size=30),
    max_segments=st.integers(0, 12),
    token_budget=st.integers(-1, 90),
    backend=backends,
    trigger=budget_triggers,
)
@example(adds=["tag"] * 30, max_segments=40, token_budget=60, backend="sdxl", trigger="")  # #80: 30 one-word tags
@example(adds=["a"], max_segments=4, token_budget=1, backend="sdxl", trigger="a_b, c")
def test_packing_never_passes_the_token_budget_or_the_segment_cap(
    adds: list[str], max_segments: int, token_budget: int, backend: str | None, trigger: str
) -> None:
    """After any run of adds the caption, as emitted, is within the budget and the segment cap.

    A fragment is added whole or not at all, and one is refused only when it does not fit. The issue's "within the
    token budget" holds for a caption that has fragments: nothing is packed when the trigger word alone is over
    the budget, and that caption is the trigger word, which packing does not shorten.
    """
    kept: list[str] = []
    for fragment in adds:
        before = list(kept)
        added = try_add_fragment(fragment, kept, max_segments, token_budget, backend, trigger_word=trigger)
        assert kept == ([*before, fragment] if added else before)
        would_be = estimate_tokens(with_trigger(trigger, ", ".join([*before, fragment])), backend)
        assert added == (len(before) < max_segments and would_be <= token_budget)
    assert len(kept) <= max_segments
    emitted = estimate_tokens(with_trigger(trigger, ", ".join(kept)), backend)
    assert caption_tokens(kept, backend, trigger_word=trigger) == emitted
    assert not kept or emitted <= token_budget


@given(
    parts=st.lists(budget_fragments, max_size=10),
    fragment=budget_fragments,
    backend=backends,
    trigger=budget_triggers,
    joiner=st.sampled_from([", ", " ", ". ", ""]),
)
@example(parts=["a"], fragment="", backend=None, trigger="", joiner=", ")
@example(parts=[" "], fragment=" ", backend="flux", trigger="ohwx", joiner=" ")
def test_appending_a_fragment_never_lowers_the_token_count(
    parts: list[str], fragment: str, backend: str | None, trigger: str, joiner: str
) -> None:
    """``caption_tokens`` only grows as fragments are appended, so a caption over budget stays over it."""
    before = caption_tokens(parts, backend, trigger_word=trigger, joiner=joiner)
    after = caption_tokens([*parts, fragment], backend, trigger_word=trigger, joiner=joiner)
    assert 0 <= before <= after
