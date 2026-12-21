"""Refinement orchestration — LLM rewrite, deterministic validation, fallback.

The deterministic assembly is always run first; its captions are the draft
*and* the fallback. A :class:`CaptionRewriter` (an LLM) rewrites the
requested variants from the same structured inputs, and every rewrite must
pass :func:`~argus_lens.assembly.coherence.check_caption` — trigger first,
no suppressed identity terms, inside the token budget, no fragments, and
grounded in the inputs. A failing rewrite gets one retry with the problems
listed; if it still fails the deterministic caption is kept. Nothing an
LLM writes reaches a caption unchecked.
"""

from __future__ import annotations

import dataclasses
import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import httpx
import structlog
from argus_cortex.backends import BackendError

from argus_lens.assembly import tag_reconcile
from argus_lens.assembly.coherence import check_caption, repair_caption
from argus_lens.assembly.token_budget import MAX_CLIP_SENTENCES, is_t5_backend
from argus_lens.declared import REFINE, REFINE_IMAGE, REFINE_VARIANTS

if TYPE_CHECKING:
    from PIL import Image

    from argus_lens.types import CaptionResult, CaptionTargetProfile

logger = structlog.get_logger()

# Terms a training caption must not contain (the LoRA learns identity visually).
IDENTITY_FORBIDDEN: frozenset[str] = frozenset(
    {
        "hair",
        "eyes",
        "freckles",
        "beard",
        "mustache",
        "moustache",
        "goatee",
        "sideburns",
        "stubble",
        "complexion",
        "blonde",
        "brunette",
        "redhead",
        "skin tone",
        "years old",
        "twenties",
        "thirties",
        "forties",
    }
)

# Glue words a fluent rewrite may add without them appearing in the inputs.
_GLUE_WORDS: frozenset[str] = frozenset(
    {
        "wearing",
        "wears",
        "dressed",
        "while",
        "standing",
        "sitting",
        "holding",
        "holds",
        "near",
        "beside",
        "next",
        "behind",
        "front",
        "background",
        "foreground",
        "scene",
        "person",
        "woman",
        "man",
        "women",
        "men",
        "people",
        "shot",
        "view",
        "photo",
        "photograph",
        "indoors",
        "outdoors",
        "also",
        "together",
        "there",
        "visible",
        "around",
        "against",
        "both",
        "one",
        "two",
        "three",
        "other",
        "another",
        "each",
        "she",
        "her",
        "they",
        "them",
        "him",
        # Placement verbs and light wording a rewrite needs to turn "day, sunlight" into fluent text.
        "sits",
        "rests",
        "hangs",
        "lies",
        "above",
        "below",
        "under",
        "daylight",
        "natural",
        "light",
        "lighting",
        "lit",
    }
)


@dataclass(frozen=True)
class VariantSpec:
    """How one caption variant is rewritten and validated.

    Attributes:
        kind: ``"list"`` (comma-separated) or ``"prose"`` (sentences).
        rules: Instructions for the rewriter; ``{budget}`` and ``{category}``
            are filled in.
        suppress_identity: Reject rewrites containing ``IDENTITY_FORBIDDEN``.
        forbidden: Further terms a rewrite must not contain.
        allow_empty: An empty rewrite is a valid answer ("nothing of this
            category is visible") rather than a failure.
    """

    kind: str
    rules: str
    suppress_identity: bool = False
    forbidden: frozenset[str] = frozenset()
    allow_empty: bool = False


# Headcount tags: noise in a training caption (the deterministic path strips them too).
HEADCOUNT_FORBIDDEN: frozenset[str] = frozenset(
    {"1girl", "1boy", "1other", "solo", "2girls", "2boys", "3girls", "multiple girls", "multiple boys"}
)

# "{list_style}" in the rules below is filled per target style by ``render_rules``.
_LIST_STYLE_ANIME = (
    "Comma-separated booru-style tags and short noun phrases (underscores or spaces are both fine), "
    "most important first. No sentences, no pronouns, no dangling words."
)
_LIST_STYLE_PHOTO = (
    "Comma-separated short noun phrases of one to three plain words, spaces not underscores "
    '("red dress", not "red_dress"), most important first. No sentences, no pronouns, no dangling words.'
)
VARIANT_SPECS: dict[str, VariantSpec] = {
    "training": VariantSpec(
        "list",
        "Tag caption for SDXL/CLIP LoRA training. {list_style}"
        " Cover framing, pose, clothing, action, setting, lighting and notable objects. "
        "Never mention hair, eyes, face, skin, body type or age: the LoRA learns identity from the pixels. "
        "No headcount tags (1girl, solo). At most {budget} CLIP tokens.",
        suppress_identity=True,
        forbidden=HEADCOUNT_FORBIDDEN,
    ),
    "training_prose": VariantSpec(
        "prose",
        "Natural-language caption for LoRA training: {length}, "
        "each with a subject and a verb. Describe framing, pose, clothing, action, setting and lighting "
        "concretely, with no hedging and no mood speculation. Never mention hair, eyes, face, skin, body "
        "type or age: the LoRA learns identity from the pixels. Refer to the subject generically "
        '("a woman", "the man"). At most {budget} {encoder} tokens.',
        suppress_identity=True,
    ),
    "zeroshot": VariantSpec(
        "list",
        "Prompt for generating this image without a LoRA. {list_style} Identity first (hair, eyes, "
        "age, build), then action, pose, clothing, lighting, setting. At most {budget} CLIP tokens.",
    ),
}
_CATEGORY_RULES = (
    "Tags and short noun phrases describing ONLY the {category} of the image, for search and grouping. "
    "{list_style}"
    ' Use plain, reusable vocabulary ("red dress", "kitchen", "cooking") so images group well.'
    "{identity_rule} If the image shows nothing of this category, return an empty string."
)
_NOT_IDENTITY = " Never include hair, eyes, face, skin, body or age: those belong to identity."
# CLIP (SDXL, SD1.5) reads ~75 tokens, so prose for it stays short; T5 (Flux, SD3) takes more.
_PROSE_LENGTH_CLIP = "one or two concise, complete, grammatical sentences, most important detail first"
_PROSE_LENGTH_T5 = "one to four complete, grammatical sentences"
_MAX_SENTENCES_CLIP = MAX_CLIP_SENTENCES
_SENTENCE_END = re.compile(r"[.!?](?:\s|$)")


def variant_spec(name: str) -> VariantSpec:
    """Return the :class:`VariantSpec` for *name* (category variants included)."""
    if name in VARIANT_SPECS:
        return VARIANT_SPECS[name]
    rules = _CATEGORY_RULES.replace("{category}", name.replace("_", " and "))
    rules = rules.replace("{identity_rule}", "" if name == "identity" else _NOT_IDENTITY)
    # Identity is the fallback bucket (every unmatched fragment lands there) and
    # usually the final caption: an empty identity rewrite is a failure, never
    # "nothing of this category" (#104, empty final_caption accepted).
    is_identity = name == "identity"
    return VariantSpec("list", rules, suppress_identity=not is_identity, allow_empty=not is_identity)


def render_rules(name: str, token_budget: int, target_backend: str | None, target_style: str = "photo") -> str:
    """Return *name*'s rewrite rules filled in for the target encoder and style.

    Photo targets get plain spaced phrases; anime targets keep booru-style tags.
    """
    t5 = is_t5_backend(target_backend)
    return (
        variant_spec(name)
        .rules.replace("{budget}", str(token_budget))
        .replace("{encoder}", "T5" if t5 else "CLIP")
        .replace("{length}", _PROSE_LENGTH_T5 if t5 else _PROSE_LENGTH_CLIP)
        .replace("{list_style}", _LIST_STYLE_ANIME if target_style == "anime" else _LIST_STYLE_PHOTO)
    )


@dataclass(frozen=True)
class RefineRequest:
    """Everything a rewriter sees for one image."""

    trigger_word: str
    tags: str
    prose: str
    buckets: dict[str, Any]
    subjects: dict[str, Any]
    drafts: dict[str, str]
    rules: dict[str, str]
    token_budget: int
    target_backend: str | None
    feedback: dict[str, list[str]] = field(default_factory=dict)
    monochrome: bool = False


@runtime_checkable
class CaptionRewriter(Protocol):
    """Rewrites draft captions; returns ``{variant_name: caption}``."""

    name: str
    model_id: str

    def rewrite(self, request: RefineRequest, image: Image.Image | None = None) -> dict[str, str]:
        """Return rewritten captions for the variants in ``request.rules``."""
        ...


_WORD = re.compile(r"[a-z0-9][a-z0-9'+-]*")


# "black and white photo": a hue word naming the medium, not an object's colour.
_MEDIUM_WORDS: frozenset[str] = frozenset(
    {"and", "or", "photo", "photograph", "photography", "portrait", "image", "picture", "print", "film", "shot"}
)


# How far a source noun may follow its hue word ("white, curly hair" -> white hair).
_HUE_NOUN_WINDOW = 3

# Words a hue word can't colour: "white with age", "is white, the man ..." name no noun, so the hue is bare.
_HUE_STOP_WORDS: frozenset[str] = frozenset(
    {"the", "a", "an", "with", "in", "on", "at", "of", "to", "by", "for", "from", "as", "but", "while", "is", "are"}
    | {"was", "were", "which", "who", "that", "this", "his", "her", "their", "its", "against", "under", "over"}
)


def _after_hue_run(words: list[str], start: int) -> list[str]:
    """*words* from *start*, without the hue words that open it: what a run of hues ending there colours."""
    while start < len(words) and words[start] in tag_reconcile.HUE_WORDS:
        start += 1
    return words[start:]


def _ungrounded_hue_pairs(text: str, tags: str, prose: str) -> list[str]:
    """``"black beard"``-style colour+noun pairs in *text* that the inputs don't state (#83).

    Used for monochrome images, where every hue word in a rewrite must come
    attached to the same noun in the inputs: inside one tag (``white hair``),
    or in a prose sentence where the noun follows the hue word after at most
    a few other modifiers ("wild, white, curly hair" grounds ``white hair``).
    """
    tag_pairs = {" ".join(_WORD.findall(t.lower().replace("_", " "))) for t in tags.split(",")}
    tag_words = {w for t in tag_pairs for w in t.split()}
    sentences = [_WORD.findall(s) for s in re.split(r"[.;:!?]", prose.lower())]
    pairs: list[tuple[str, str]] = []
    # Pair per sentence/clause, so "His beard is white. The man ..." never yields "white the". A comma is no break:
    # "a black, curly beard" still pairs "black" with what follows rather than passing as a bare hue. A hue before a
    # function word ("white with age", "is white, the man") is bare. Every hue in a run of them pairs with the word
    # after the run, so "red black beard" checks red beard as well as black beard.
    for chunk in re.split(r"[.;:!?]", text.lower().replace("_", " ")):
        words = _WORD.findall(chunk)
        for i, w in enumerate(words):
            if w not in tag_reconcile.HUE_WORDS:
                continue
            nxt = next(iter(_after_hue_run(words, i + 1)), "")
            if nxt not in _MEDIUM_WORDS:
                pairs.append((w, "" if nxt in _HUE_STOP_WORDS else nxt))

    def grounded(hue: str, noun: str) -> bool:
        if not noun:  # a bare trailing hue word: any mention of it will do
            return hue in tag_words or any(hue in toks for toks in sentences)
        # The inputs are read the way the rewrite was paired: a run of hues colours the word after the run, so the
        # tag or prose "red black beard" states red beard as well as black beard.
        for toks in (t.split() for t in tag_pairs):  # whole words: not "bored hair"
            for i, tok in enumerate(toks):
                if tok == hue and _after_hue_run(toks, i + 1)[:1] == [noun]:
                    return True
        for toks in sentences:
            for i, tok in enumerate(toks):
                if tok != hue:
                    continue
                for nxt in _after_hue_run(toks, i + 1)[:_HUE_NOUN_WINDOW]:
                    if nxt == noun:
                        return True
                    if nxt in tag_reconcile.HUE_WORDS:
                        break  # "a white shirt and black hair": the next hue word claims the noun
        return False

    return [f"{h} {n}".strip() for h, n in dict.fromkeys(pairs) if not grounded(h, n)]


def _plain_phrases(text: str, trigger_word: str) -> str:
    """De-underscore a list caption for photo targets, leaving the trigger word (``ohwx_woman``) intact."""
    trigger = trigger_word.strip()
    if not trigger:
        return text.replace("_", " ")
    # The trigger is kept wherever it stands as a whole token, not only as an item of its own:
    # "ohwx_woman in red_dress" -> "ohwx_woman in red dress".
    parts = re.split(rf"((?<![\w-]){re.escape(trigger)}(?![\w-]))", text)
    return "".join(part if part == trigger else part.replace("_", " ") for part in parts)


def _vocabulary(*texts: str) -> frozenset[str]:
    """Lower-cased words in *texts* (underscored tags split), plus glue words."""
    words: set[str] = set(_GLUE_WORDS)
    for text in texts:
        words.update(_WORD.findall(text.lower().replace("_", " ")))
    return frozenset(words)


class Refiner:
    """Rewrite selected variants of a :class:`CaptionResult` with an LLM, safely.

    Args:
        rewriter: The :class:`CaptionRewriter` (e.g. ``OpenAICompatRewriter``).
        variants: Variant names to rewrite. Defaults to the two training
            captions; add ``"identity"``, ``"wardrobe"``, ``"setting"`` ... to
            rewrite category captions too, or pass ``None`` for every variant.
        send_image: Pass the image to the rewriter (needs a vision model). The
            grounding check is relaxed accordingly, since the model may then
            legitimately name things the tagger and captioner missed.
        max_novel_ratio: Share of content words allowed outside the inputs.
        retries: Extra attempts for variants that fail validation.
        unavailable_cooldown_s: After the endpoint refuses a connection,
            skip refinement for this long instead of retrying every image.
    """

    def __init__(
        self,
        rewriter: CaptionRewriter,
        *,
        variants: tuple[str, ...] | None = ("training", "training_prose"),
        send_image: bool = False,
        max_novel_ratio: float | None = None,
        retries: int = 1,
        unavailable_cooldown_s: float = 60.0,
    ) -> None:
        self.rewriter = rewriter
        self.variants = variants
        self.send_image = send_image
        self.max_novel_ratio = max_novel_ratio if max_novel_ratio is not None else (0.4 if send_image else 0.25)
        self.retries = retries
        self.unavailable_cooldown_s = unavailable_cooldown_s
        self._unavailable_until = 0.0

    def _problems(
        self,
        name: str,
        text: str,
        request: RefineRequest,
        vocab: frozenset[str],
        reconciled_away: frozenset[str] = frozenset(),
    ) -> list[str]:
        """Validate one rewrite against its spec.

        *reconciled_away* are tags tag reconciliation dropped (``girl`` beside
        ``woman``, ``beard`` on a moustache) that the description does not
        name: a rewrite may not put them back.
        """
        spec = variant_spec(name)
        problems = check_caption(
            text,
            spec.kind,
            trigger_word=request.trigger_word,
            forbidden_words=(IDENTITY_FORBIDDEN if spec.suppress_identity else frozenset())
            | spec.forbidden
            | reconciled_away,
            token_budget=request.token_budget,
            target_backend=request.target_backend if spec.kind == "prose" else None,
            allowed_vocabulary=vocab,
            max_novel_ratio=self.max_novel_ratio,
        )
        if spec.kind == "prose" and not is_t5_backend(request.target_backend):
            sentences = len(_SENTENCE_END.findall(text.strip()))
            if sentences > _MAX_SENTENCES_CLIP:
                problems.append(f"too many sentences for a CLIP target ({sentences} > {_MAX_SENTENCES_CLIP})")
        if request.monochrome and (pairs := _ungrounded_hue_pairs(text, request.tags, request.prose)):
            problems.append(f"black-and-white image: colour not stated in the inputs: {', '.join(pairs[:5])}")
        return problems

    def refine(
        self,
        result: CaptionResult,
        profile: CaptionTargetProfile,
        *,
        trigger_word: str = "",
        image: Image.Image | None = None,
    ) -> CaptionResult:
        """Return a copy of *result* with validated rewrites applied.

        ``metadata["refine"]`` records the model, which variants were
        accepted, and the problems behind any rejection. A rewriter error
        (endpoint down, bad JSON) leaves the deterministic captions in place.
        """
        wanted = result.caption_variants if self.variants is None else self.variants  # () refines nothing
        names = [n for n in wanted if n in result.caption_variants]
        if not names:
            return result
        if time.monotonic() < self._unavailable_until:
            # Endpoint was unreachable moments ago: don't stall every image on it.
            record = {"rewriter": self.rewriter.name, "model": self.rewriter.model_id, "skipped": "unavailable"}
            return dataclasses.replace(result, metadata={**result.metadata, "refine": record})
        # Reconciled tags (no "girl" beside "woman", no bare "black"/"white" on a
        # B&W photo): the rewriter must not see, or be grounded in, what assembly settled.
        tags = result.metadata.get("reconciled_tags", result.raw_tags)
        prose_words = set(_WORD.findall(result.raw_prose.lower()))
        reconciled_away = frozenset(
            t
            for t in result.metadata.get("tag_reconcile", {}).get("dropped", [])
            # Bare black/white on a B&W photo: "black and white photo" is fine, and
            # "black beard" is policed by the hue-grounding check instead.
            if t not in tag_reconcile.MONOCHROME_COLOUR_TAGS and not set(_WORD.findall(t)) <= prose_words
        )
        request = RefineRequest(
            trigger_word=trigger_word,
            tags=tags,
            prose=result.raw_prose,
            buckets=result.metadata.get("buckets", {}),
            subjects=result.metadata.get("subjects", {}),
            drafts={n: result.caption_variants[n] for n in names},
            rules={
                n: render_rules(n, profile.token_budget.budget, profile.target_backend, profile.target_style)
                for n in names
            },
            token_budget=profile.token_budget.budget,
            target_backend=profile.target_backend,
            monochrome=bool(result.metadata.get("monochrome")),
        )
        vocab = _vocabulary(tags, result.raw_prose, trigger_word)
        accepted: dict[str, str] = {}
        rejected: dict[str, list[str]] = {}
        pending = list(names)
        attempts = 0
        error: str | None = None
        while pending and attempts <= self.retries:
            attempts += 1
            try:
                out = self.rewriter.rewrite(request, image if self.send_image else None)
            except Exception as exc:  # noqa: BLE001 - any rewriter failure falls back to deterministic
                # Cortex's RemoteBackend wraps transport errors in BackendError; judge by the cause.
                cause = exc.__cause__ if isinstance(exc, BackendError) and exc.__cause__ is not None else exc
                error = f"{type(cause).__name__}: {exc}"
                if isinstance(cause, (ConnectionError, httpx.ConnectError, httpx.ConnectTimeout)):
                    self._unavailable_until = time.monotonic() + self.unavailable_cooldown_s
                    logger.warning("refine.unavailable", error=error, cooldown_s=self.unavailable_cooldown_s)
                else:
                    logger.warning("refine.error", error=error)
                break
            feedback: dict[str, list[str]] = {}
            for name in pending:
                spec = variant_spec(name)
                text = (out.get(name) or "").strip()
                if text and spec.kind == "list" and profile.target_style != "anime":
                    text = _plain_phrases(text, trigger_word)
                if text:
                    text, _ = repair_caption(text, spec.kind, trigger_word=trigger_word)
                if spec.allow_empty and name in out and text.strip() in ("", trigger_word.strip()):
                    accepted[name] = trigger_word.strip()  # "nothing of this category" is an answer
                    continue
                problems = (
                    self._problems(name, text, request, vocab, reconciled_away) if text else ["missing from response"]
                )
                if problems:
                    feedback[name] = problems
                else:
                    accepted[name] = text
            pending = list(feedback)
            rejected = feedback
            request = dataclasses.replace(
                request,
                rules={n: request.rules[n] for n in pending},
                drafts={n: request.drafts[n] for n in pending},
                feedback=feedback,
            )

        variants = {**result.caption_variants, **accepted}
        record: dict[str, Any] = {
            "rewriter": self.rewriter.name,
            "model": self.rewriter.model_id,
            "accepted": sorted(accepted),
            "rejected": rejected,
            "attempts": attempts,
        }
        if error:
            record["error"] = error
        notes = list(result.compaction_notes)
        if accepted:
            notes.append(f"Refined {', '.join(sorted(accepted))} with {self.rewriter.model_id}.")
        if rejected:
            notes.append(f"Kept deterministic {', '.join(sorted(rejected))} (refinement failed validation).")
        return dataclasses.replace(
            result,
            caption_variants=variants,
            final_caption=variants.get(result.selected_category, result.final_caption),
            compaction_notes=notes,
            metadata={**result.metadata, "refine": record},
        )


def refine_opted_out() -> bool:
    """True when ``ARGUS_LENS_REFINE`` is ``off``/``0``/``false``/``no``/``none``."""
    return (REFINE.get() or "").lower() in ("0", "false", "no", "off", "none")


def refiner_from_env() -> Refiner | None:
    """Build a :class:`Refiner` from ``ARGUS_REFINE_*`` env vars; on unless opted out.

    Refinement is on by default: ``ARGUS_LENS_REFINE=off`` (or ``0``/``false``/``no``)
    disables it. ``ARGUS_LENS_REFINE_MODEL`` (default ``qwen3:8b``),
    ``ARGUS_LENS_REFINE_BASE_URL`` (default Ollama on localhost) and
    ``ARGUS_LENS_REFINE_API_KEY`` locate the model; ``ARGUS_LENS_REFINE_VARIANTS``
    (comma-separated, default ``all``) picks what to rewrite, and
    ``ARGUS_LENS_REFINE_IMAGE`` (``true`` sends the image to a vision model) tunes it.
    An unreachable endpoint leaves the deterministic captions in place.
    Used by ``argus-lens serve`` so the server and its UIs get refinement
    without code changes.
    """
    if refine_opted_out():
        return None
    from argus_lens.refine.openai_compat import OpenAICompatRewriter

    return Refiner(
        OpenAICompatRewriter(),
        variants=parse_variants(REFINE_VARIANTS.get() or "all"),
        send_image=(REFINE_IMAGE.get() or "").lower() in ("1", "true", "yes"),
    )


def parse_variants(spec: str) -> tuple[str, ...] | None:
    """Parse a comma-separated variant list; ``all`` (or empty) means every variant (``None``)."""
    names = tuple(v.strip() for v in spec.split(",") if v.strip())
    return None if not names or "all" in names else names
