"""Caption-quality metrics.

Reference-free (need only the image + the model's own output):

* :func:`tag_prose_contradiction` — does the prose assert a colour or posture
  that contradicts the tags? This is the flagship: it targets the hallucination
  problem directly and needs no ground truth.
* :func:`token_budget_adherence` — do the budget-bound variants fit SDXL/Flux limits?
* :func:`redundancy_rate` — how much the deterministic filters had to strip.
* :func:`clip_score` — image↔caption alignment (optional; needs the ``eval`` extra).
* :func:`~argus_lens.eval.faithfulness.faithfulness` — share of claims a VLM judge
  says the image doesn't support, before and after assembly (optional; needs a judge).

Reference-based (need a labelled manifest):

* :func:`tag_coverage` — recall of the expected high-confidence tags.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from argus_lens.assembly.token_budget import estimate_tokens
from argus_lens.contradiction import tag_prose_contradiction
from argus_lens.eval.faithfulness import DEFAULT_THRESHOLD, faithfulness
from argus_lens.types import BACKEND_TOKEN_BUDGETS, DEFAULT_TOKEN_BUDGET

if TYPE_CHECKING:
    from PIL import Image

    from argus_lens.eval.dataset import EvalItem
    from argus_lens.eval.faithfulness import FaithfulnessJudge
    from argus_lens.types import CaptionResult


# ---------------------------------------------------------------------------
# Token-budget adherence (reference-free)
# ---------------------------------------------------------------------------

# Variants whose length is governed by the token budget (see assembly/*).
_BUDGET_VARIANTS: tuple[str, ...] = ("training", "zeroshot")


def token_budget_adherence(result: CaptionResult, target_backend: str) -> dict:
    """Token counts for the budget-bound variants and whether they overflow.

    Returns ``{budget, tokens: {variant: n}, over_budget: {variant: bool},
    any_over: bool}``.
    """
    budget = BACKEND_TOKEN_BUDGETS.get((target_backend or "").lower().strip(), DEFAULT_TOKEN_BUDGET)
    tokens: dict[str, int] = {}
    over: dict[str, bool] = {}
    for variant in _BUDGET_VARIANTS:
        text = result.caption_variants.get(variant, "")
        n = estimate_tokens(text, target_backend)
        tokens[variant] = n
        over[variant] = n > budget
    return {"budget": budget, "tokens": tokens, "over_budget": over, "any_over": any(over.values())}


# ---------------------------------------------------------------------------
# Redundancy / filler (reference-free)
# ---------------------------------------------------------------------------


def redundancy_rate(result: CaptionResult) -> dict:
    """How much material the deterministic filters stripped, relative to what survived.

    ``rate = removed / (removed + kept)`` where *kept* is the comma-separated
    fragment count of the final caption. Higher means the raw model output was
    noisier / more redundant. Returns ``{removed, kept, rate}``.
    """
    removed = len(result.removed_phrases)
    kept = len([f for f in result.final_caption.split(",") if f.strip()])
    denom = removed + kept
    return {"removed": removed, "kept": kept, "rate": (removed / denom if denom else 0.0)}


# ---------------------------------------------------------------------------
# Tag coverage (reference-based)
# ---------------------------------------------------------------------------


def _tag_present(tag: str, haystack: str) -> bool:
    """True when every content word of *tag* appears in *haystack*."""
    parts = [w for w in tag.lower().replace("_", " ").split() if len(w) > 1]
    return bool(parts) and all(re.search(rf"\b{re.escape(w)}\b", haystack) for w in parts)


def tag_coverage(result: CaptionResult, expected_tags: tuple[str, ...]) -> dict | None:
    """Recall of the expected high-confidence tags in the caption output.

    Returns ``{recall, hits, total, missed}`` or ``None`` when there are no
    labels. Searches both the final caption and the raw tag output.
    """
    if not expected_tags:
        return None
    haystack = f"{result.final_caption} {result.raw_tags}".lower()
    hits = [t for t in expected_tags if _tag_present(t, haystack)]
    missed = [t for t in expected_tags if t not in hits]
    return {"recall": len(hits) / len(expected_tags), "hits": len(hits), "total": len(expected_tags), "missed": missed}


# ---------------------------------------------------------------------------
# CLIPScore (optional; needs the `eval` extra: torch + transformers)
# ---------------------------------------------------------------------------


class ClipScorer:
    """Lazy CLIP image↔text cosine similarity. Built via :func:`try_build_clip_scorer`."""

    def __init__(self, model_id: str = "openai/clip-vit-base-patch32", device: str = "cpu") -> None:
        import torch  # noqa: PLC0415 - optional dep, imported only when CLIP is requested
        from transformers import CLIPModel, CLIPProcessor  # noqa: PLC0415

        self._torch = torch
        self._device = device
        self._model = CLIPModel.from_pretrained(model_id).to(device).eval()
        self._processor = CLIPProcessor.from_pretrained(model_id)

    def score(self, image: Image.Image, caption: str) -> float:
        """Cosine similarity between the image and caption embeddings (roughly [-1, 1])."""
        torch = self._torch
        inputs = self._processor(
            text=[caption or " "], images=image, return_tensors="pt", padding=True, truncation=True
        ).to(self._device)
        with torch.no_grad():
            out = self._model(**inputs)
            img = out.image_embeds / out.image_embeds.norm(p=2, dim=-1, keepdim=True)
            txt = out.text_embeds / out.text_embeds.norm(p=2, dim=-1, keepdim=True)
            return float((img * txt).sum(dim=-1).item())


def try_build_clip_scorer(device: str = "cpu") -> ClipScorer | None:
    """Return a :class:`ClipScorer`, or ``None`` if CLIP can't be built.

    Degrades to ``None`` not only when torch/transformers are missing
    (``ImportError``) but also when the weights can't be loaded — offline with
    an uncached model (``OSError`` / hub errors) or an unusable device
    (``RuntimeError``) — so ``--clip`` on such a box skips instead of crashing.
    """
    try:
        return ClipScorer(device=device)
    except (ImportError, OSError, RuntimeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Per-item aggregation
# ---------------------------------------------------------------------------


def compute_metrics(
    item: EvalItem,
    result: CaptionResult,
    *,
    image: Image.Image | None = None,
    clip_scorer: ClipScorer | None = None,
    judge: FaithfulnessJudge | None = None,
    judge_threshold: float = DEFAULT_THRESHOLD,
    trigger_word: str = "",
) -> dict:
    """Compute every applicable metric for one captioned item.

    Reference-based metrics are included only when *item* carries labels;
    CLIPScore only when a *clip_scorer* and *image* are supplied; faithfulness
    only when a *judge* and *image* are. A judge failure (endpoint down, bad
    response) becomes ``{"error": ...}`` under ``faithfulness`` and leaves the
    other metrics standing (:func:`judge_caption` catches it). A CLIP failure
    does the same: ``clip`` is ``None`` and ``clip_error`` says why.
    """
    metrics: dict = {
        "contradiction": tag_prose_contradiction(result),
        "budget": token_budget_adherence(result, item.target_backend),
        "redundancy": redundancy_rate(result),
        "coverage": tag_coverage(result, item.expected_tags),
    }
    if clip_scorer is not None and image is not None:
        # Always score the model's own caption — a labelled item's reference
        # caption would measure the reference, not the model under evaluation.
        try:
            metrics["clip"] = clip_scorer.score(image, result.final_caption)
        except Exception as exc:  # noqa: BLE001 - a CLIP failure must not discard the caption's other metrics
            metrics["clip"] = None
            metrics["clip_error"] = f"{type(exc).__name__}: {exc}"
    else:
        metrics["clip"] = None
    metrics["faithfulness"] = None
    if judge is not None and image is not None:
        metrics["faithfulness"] = judge_caption(
            judge, image, result, trigger_word=trigger_word, threshold=judge_threshold
        )
    return metrics


def judge_caption(
    judge: FaithfulnessJudge,
    image: Image.Image,
    result: CaptionResult,
    *,
    trigger_word: str = "",
    threshold: float = DEFAULT_THRESHOLD,
) -> dict:
    """:func:`faithfulness`, with a judge failure returned as ``{"error": ...}`` instead of raised."""
    try:
        return faithfulness(judge, image, result, trigger_word=trigger_word, threshold=threshold)
    except Exception as exc:  # noqa: BLE001 - a judge outage must not discard the caption's other metrics
        return {"error": f"{type(exc).__name__}: {exc}"}
