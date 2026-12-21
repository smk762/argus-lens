"""Caption rewriter over any OpenAI-compatible chat endpoint.

Works with Ollama, vLLM, LM Studio, llama.cpp server, or a hosted gateway.
A text-only instruct model is enough (it reads the tags and prose); pass
``send_image=True`` to the :class:`~argus_lens.refine.Refiner` with a vision
model to let it look at the pixels too. Requests use ``temperature=0`` and a
fixed ``seed`` so runs are reproducible on servers that honour them.
"""

from __future__ import annotations

import json
import os
import re
from typing import TYPE_CHECKING, Any

import httpx
from argus_cortex.backends import BackendError, RemoteBackend, RemoteProvider

from argus_lens.backends.openai_compat import _DEFAULT_MAX_SIDE, _extract_content, prepare_image
from argus_lens.declared import REFINE_API_KEY, REFINE_BASE_URL, REFINE_MODEL, REFINE_REASONING_EFFORT

if TYPE_CHECKING:
    from PIL import Image

    from argus_lens.refine.refiner import RefineRequest

_DEFAULT_BASE_URL = "http://localhost:11434/v1"
_DEFAULT_MODEL = "qwen3:8b"

SYSTEM_PROMPT = (
    "You turn machine-generated image annotations into clean captions for diffusion-model training "
    "and dataset search. For ONE image you receive: tags from an image tagger, a description from a "
    "captioning model, the tags grouped by category, a person count, and draft captions assembled "
    "mechanically from those inputs (the drafts can be choppy or repetitive). Rewrite each requested "
    "caption so it follows its rules and reads naturally.\n"
    "- Use only facts present in the inputs (or visible in the image, if one is attached). Never invent.\n"
    "- When the tags and the description disagree about WHAT is in the image, trust the tags. For details "
    "the tagger cannot express (a moustache rather than a beard, an adult rather than a child), trust the "
    "description.\n"
    "- If monochrome is true the image is black and white: never give a person, garment or object a "
    "colour the inputs do not already state for it.\n"
    "- Begin every caption with the trigger word, if one is given, followed by a comma.\n"
    '- No markdown, no hedging ("appears to be", "possibly"), no filler ("The image shows").\n'
    '- List captions separate every item with a comma: "man, beard, uniform", never "man beard uniform".\n'
    "Reply with ONLY a JSON object mapping each requested caption name to its text, e.g.\n"
    '{"identity": "man, mustache, white hair", "training_prose": "A man in a dark suit stands by a window."}'
)

_JSON_OBJECT = re.compile(r"\{.*\}", re.S)


def parse_rewrite(content: str) -> dict[str, str]:
    """Parse the rewriter's JSON reply, tolerating code fences and chatter around it."""
    match = _JSON_OBJECT.search(content)
    if not match:
        raise ValueError("rewriter reply contained no JSON object")
    data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError("rewriter reply was not a JSON object")
    return {str(k): v.strip() for k, v in data.items() if isinstance(v, str)}


def build_user_message(request: RefineRequest) -> str:
    """Render a :class:`RefineRequest` as the user turn."""
    payload: dict[str, Any] = {
        "trigger_word": request.trigger_word or None,
        "tags": request.tags,
        "description": request.prose,
        "tags_by_category": request.buckets.get("tags", {}),
        "person_count": request.subjects.get("count"),
        "monochrome": request.monochrome,
        "drafts": request.drafts,
        "captions_to_write": request.rules,
    }
    text = json.dumps(payload, ensure_ascii=False, indent=1)
    if request.feedback:
        lines = [f"- {name}: {'; '.join(problems)}" for name, problems in request.feedback.items()]
        text += "\n\nYour previous attempt was rejected. Fix these problems:\n" + "\n".join(lines)
    return text


class OpenAICompatRewriter:
    """:class:`~argus_lens.refine.CaptionRewriter` backed by ``/chat/completions``.

    Endpoint, model and key resolve from arguments, then
    ``ARGUS_LENS_REFINE_BASE_URL`` / ``ARGUS_LENS_REFINE_MODEL`` / ``ARGUS_LENS_REFINE_API_KEY``,
    then defaults (Ollama on localhost, ``qwen3:8b``).

    *reasoning_effort* (``ARGUS_LENS_REFINE_REASONING_EFFORT``, default ``"none"``)
    turns off "thinking" on hybrid reasoning models such as Qwen3: left on,
    they spend the token budget reasoning and return empty content. A server
    that rejects the parameter (HTTP 400) is retried once without it; if
    that retry succeeds it is not sent again. Pass ``""`` to never send it.
    """

    name = "openai-compat"

    def __init__(
        self,
        base_url: str | None = None,
        model_id: str | None = None,
        api_key: str | None = None,
        *,
        temperature: float = 0.0,
        seed: int | None = 0,
        max_tokens: int = 2000,
        timeout: float = 120.0,
        reasoning_effort: str | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        """Resolve endpoint settings; the HTTP client is created lazily."""
        self.base_url = (base_url or REFINE_BASE_URL.get() or _DEFAULT_BASE_URL).rstrip("/")
        self.model_id = model_id or REFINE_MODEL.get() or _DEFAULT_MODEL
        self.api_key = api_key or REFINE_API_KEY.get() or None
        self.temperature = temperature
        self.seed = seed
        self.max_tokens = max_tokens
        self.timeout = timeout
        if reasoning_effort is None:
            # A blank value switches the parameter off, so it is read from the environment, where Setting.get()
            # would treat blank as unset and fall back to "none".
            blank = any(
                os.environ.get(n) == "" for n in (REFINE_REASONING_EFFORT.name, *REFINE_REASONING_EFFORT.aliases)
            )
            reasoning_effort = (
                "" if blank and not REFINE_REASONING_EFFORT.get() else REFINE_REASONING_EFFORT.get() or "none"
            )
        self.reasoning_effort = reasoning_effort or None
        # Short connect timeout: an absent endpoint should fail fast, not stall captioning.
        # httpx takes a Timeout wherever cortex passes its float through.
        self._remote = RemoteBackend.from_provider(
            RemoteProvider.OPENAI_COMPAT,
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=httpx.Timeout(self.timeout, connect=min(self.timeout, 5.0)),  # type: ignore[arg-type]
        )
        self._remote._http = client  # cortex's injection point; None means "build on first use"

    def _post(self, payload: dict[str, Any]) -> dict:
        """POST one chat completion, once: the refiner has its own retry loop and an outage cooldown.

        Under an engine's caption, an Ollama iris serves is leased (``ollama:<model>``) for the call (#200).
        """
        from argus_lens.remote_gpu import remote_call  # noqa: PLC0415

        with remote_call("refine", self.model_id, self.base_url) as url:
            return self._remote.post_json("/chat/completions", payload, attempts=1, base_url=url)

    def rewrite(self, request: RefineRequest, image: Image.Image | None = None) -> dict[str, str]:
        """POST one chat completion and parse the JSON caption map."""
        user: Any = build_user_message(request)
        if image is not None:
            from argus_lens.reconcile.verifiers.openai_compat import encode_data_url

            image = prepare_image(image, _DEFAULT_MAX_SIDE)
            user = [{"type": "text", "text": user}, {"type": "image_url", "image_url": {"url": encode_data_url(image)}}]
        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.seed is not None:
            payload["seed"] = self.seed
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        try:
            data = self._post(payload)
        except BackendError as exc:
            if not ("reasoning_effort" in payload and _status(exc) == 400):
                raise
            # Maybe the server doesn't know the parameter: retry without it, and drop it for
            # later calls only if that worked. Any other 400 (oversized image, context length)
            # fails the retry too and must not switch thinking back on for every later caption.
            data = self._post({k: v for k, v in payload.items() if k != "reasoning_effort"})
            self.reasoning_effort = None
        return parse_rewrite(_extract_content(data))

    def close(self) -> None:
        """Close the HTTP client."""
        self._remote.unload()


def _status(exc: BackendError) -> int | None:
    """The HTTP status behind a cortex ``BackendError``, or ``None`` when no response came back."""
    cause = exc.__cause__
    return cause.response.status_code if isinstance(cause, httpx.HTTPStatusError) else None
