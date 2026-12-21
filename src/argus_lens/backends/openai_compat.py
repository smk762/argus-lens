"""Generic OpenAI-compatible backend — point at any /v1 chat-completions server.

Works with any service that speaks the OpenAI ``/chat/completions`` wire format
and accepts ``image_url`` data URIs, including:

* **Ollama** (``http://localhost:11434/v1``) with a vision model
  (``qwen3-vl:8b-instruct``, ``gemma3``, ``llama3.2-vision``, ``llava``, ...)
* **vLLM**, **LM Studio**, **LocalAI**, **llama.cpp** server
* Hosted OpenAI-compatible proxies / gateways

Unlike the ``openai`` backend (official SDK) or ``nvidia-nim`` (fixed NVIDIA
endpoint), this backend has **no required API key** — local servers usually
don't need one — and the endpoint is fully configurable.
"""

from __future__ import annotations

import base64
import io
from typing import Any

from argus_cortex.backends import RemoteBackend, RemoteProvider
from PIL import Image

from argus_lens.backends.base import CloudBackend
from argus_lens.declared import (
    OPENAI_COMPAT_API_KEY,
    OPENAI_COMPAT_BASE_URL,
    OPENAI_COMPAT_MAX_SIDE,
    OPENAI_COMPAT_MODEL,
    OPENAI_COMPAT_PROMPT,
)

_DEFAULT_BASE_URL = "http://localhost:11434/v1"  # Ollama default
_DEFAULT_MODEL = "llava"

# Named user prompts. ``prompt`` may be one of these names or literal text.
# "straightforward", "descriptive" and "booru" follow JoyCaption Beta One's
# trained prompt modes but work with any instruction-tuned VLM; keep their
# wording as trained. "grounded" is "straightforward" adjusted for small
# general VLMs (e.g. qwen3-vl:2b), which state guessed counts, misread text
# and affiliations, and colours of a black-and-white photo as fact (#83, #87).
PROMPT_PRESETS: dict[str, str] = {
    "detailed": "Describe this image in detail.",
    "straightforward": (
        "Write a straightforward caption for this image. Begin with the main subject and medium. "
        "Mention pivotal elements (people, objects, scenery) using confident, definite language. "
        "Focus on concrete details like color, shape, texture, and spatial relationships. "
        "Show how elements interact. Omit mood and speculative wording. "
        "Never mention what's absent, resolution, or unobservable details. "
        'Keep the description concise, without starting with "This image is" or similar phrasing.'
    ),
    "grounded": (
        "Write a straightforward caption for this image. Begin with the main subject and medium; "
        "if the image is black and white or sepia, say so and do not name the colours of things in it. "
        "Mention pivotal elements (people, objects, scenery) plainly and directly. "
        "Focus on concrete details like shape, texture, colour and spatial relationships. "
        "Show how elements interact. Omit mood and speculative wording. "
        "Give a number only for things you can count one by one, and quote text only when you can read "
        "every letter; otherwise describe them without the number or the words. "
        "Do not name a person's army, side, organisation or rank unless it is written in the image. "
        "Never mention what's absent, resolution, or unobservable details. "
        'Keep the description concise, without starting with "This image is" or similar phrasing.'
    ),
    "descriptive": "Write a long descriptive caption for this image in a formal tone.",
    "booru": "Write a list of Booru-like tags for this image.",
    "count": (
        "How many people are visible in this image, including partially visible people and "
        "reflections? Answer with a single integer and nothing else."
    ),
}
# "straightforward" is the default (#104): on a <=4B VLM, "detailed" ("Describe
# this image in detail.") produced editorial copy (mood words, "This image
# shows ..." openers) at ~2x the length, and "grounded"'s extra rules caused
# numbered lists and absence statements. Keep "detailed" as an opt-in preset.
_DEFAULT_PROMPT = "straightforward"
# Long edge sent to the server. A 3600x2400 photo costs ~4k vision tokens and
# overflows Ollama's default 4096 context; 1024 px is ~1.1k and loses nothing a
# caption needs.
_DEFAULT_MAX_SIDE = 1024


def prepare_image(image: Image.Image, max_side: int | None) -> Image.Image:
    """RGB copy of *image*, downscaled so its long edge is at most *max_side* (0/None = as is)."""
    image = image.convert("RGB")
    if max_side and max(image.size) > max_side:
        image = image.copy()
        image.thumbnail((max_side, max_side), Image.LANCZOS)
    return image


def _extract_content(data: Any) -> str:
    """Pull the assistant text out of a chat-completions response body.

    Tolerates the shape variance of OpenAI-compatible servers: missing or
    empty ``choices``, ``null`` content (refusals / content filters), and
    list-form content parts. Raises a clear RuntimeError instead of an opaque
    AttributeError/IndexError/KeyError when no caption text is present.
    """
    try:
        choice = data["choices"][0]
        message = choice["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"unexpected chat-completions response shape: {exc!r}") from exc
    if not isinstance(choice, dict) or not isinstance(message, dict):
        # e.g. ``"message": null`` on some servers' content-filter / error paths.
        raise RuntimeError(f"unexpected chat-completions response shape: message is {message!r}")
    content = message.get("content")
    if isinstance(content, list):
        # Some vision servers return content as a list of typed parts; non-text parts may carry
        # ``"text": null`` (image / refusal parts), so only string text is joined.
        content = "".join(
            text for part in content if isinstance(part, dict) and isinstance(text := part.get("text"), str)
        )
    if not isinstance(content, str) or not content.strip():
        if message.get("reasoning") and choice.get("finish_reason") == "length":
            raise RuntimeError(
                "model spent its whole token budget reasoning and returned no caption: use a "
                "non-thinking variant (e.g. qwen3-vl:8b-instruct) or raise max_tokens"
            )
        raise RuntimeError("chat-completions response contained no caption text (empty or null content)")
    return content.strip()


class OpenAICompatBackend(CloudBackend):
    """Caption via any OpenAI-compatible ``/chat/completions`` endpoint.

    The endpoint and model are resolved from (in order) constructor arguments,
    environment variables, then defaults:

    * ``base_url`` / ``ARGUS_LENS_OPENAI_COMPAT_BASE_URL`` (default Ollama localhost)
    * ``model_id`` / ``ARGUS_LENS_OPENAI_COMPAT_MODEL`` (default ``llava``)
    * ``api_key`` / ``ARGUS_LENS_OPENAI_COMPAT_API_KEY`` (optional)
    * ``prompt`` / ``ARGUS_LENS_OPENAI_COMPAT_PROMPT`` — a ``PROMPT_PRESETS`` name
      or literal user-prompt text (default ``straightforward``)
    * ``max_image_side`` / ``ARGUS_LENS_OPENAI_COMPAT_MAX_SIDE`` — long edge the
      image is downscaled to before sending (default 1024; 0 = full size)

    Prefer non-thinking model variants (``qwen3-vl:8b-instruct`` rather than
    ``qwen3-vl:8b``): thinking variants reason before answering, which is
    slower and can exhaust *max_tokens* before any caption is written.
    """

    name = "openai-compat"
    style = "photo"
    env_var = OPENAI_COMPAT_API_KEY.name
    remote_model = True  # a model served elsewhere: its calls lease from iris, never under lens's own lease (#200)
    estimated_cost_per_image = 0.0

    def __init__(
        self,
        api_key: str | None = None,
        model_id: str | None = None,
        system_prompt: str | None = None,
        base_url: str | None = None,
        max_tokens: int = 300,
        timeout: float = 300.0,
        prompt: str | None = None,
        temperature: float | None = None,
        max_image_side: int | None = None,
        **kwargs: Any,
    ) -> None:
        """Resolve the endpoint from argument, env var, or the Ollama localhost default."""
        super().__init__(api_key=api_key, model_id=model_id, system_prompt=system_prompt, **kwargs)
        self._base_url = base_url or OPENAI_COMPAT_BASE_URL.get() or _DEFAULT_BASE_URL
        self._prompt = prompt or OPENAI_COMPAT_PROMPT.get() or _DEFAULT_PROMPT
        self._temperature = temperature
        if max_image_side is None:
            max_image_side = int(OPENAI_COMPAT_MAX_SIDE.get() or _DEFAULT_MAX_SIDE)
        self._max_image_side = max_image_side
        self._max_tokens = max_tokens
        self._timeout = timeout
        self._remote: RemoteBackend | None = None

    @property
    def model_id(self) -> str:
        """Model to query: constructor, ``ARGUS_LENS_OPENAI_COMPAT_MODEL``, or ``llava``."""
        return self._model_id or OPENAI_COMPAT_MODEL.get() or _DEFAULT_MODEL

    @property
    def prompt_preset(self) -> str:
        """The ``PROMPT_PRESETS`` name in use, or ``"custom"`` for literal text, which is never recorded (#188)."""
        return self._prompt if self._prompt in PROMPT_PRESETS else "custom"

    @property
    def user_prompt(self) -> str:
        """The user-turn text sent with each image (preset name resolved)."""
        return PROMPT_PRESETS.get(self._prompt, self._prompt)

    def _env_key(self) -> str:
        return OPENAI_COMPAT_API_KEY.get() or ""

    def _optional_api_key(self) -> str | None:
        """Like ``resolve_api_key`` but returns ``None`` instead of raising.

        Local servers (Ollama, vLLM, LM Studio) typically need no credentials.
        """
        if self._api_key:
            return self._api_key
        return OPENAI_COMPAT_API_KEY.get()

    def load(self, device: str = "auto") -> None:
        """Address the endpoint through cortex's ``RemoteBackend``, with a bearer token only if one is set."""
        self._remote = RemoteBackend.from_provider(
            RemoteProvider.OPENAI_COMPAT,
            base_url=self._base_url,
            api_key=self._optional_api_key(),
            timeout=self._timeout,
        )

    def caption_image(self, image: Image.Image) -> str:
        """Send the image as a base64 data URI to ``/chat/completions`` and return the reply."""
        if self._remote is None:
            self.load()

        buf = io.BytesIO()
        prepare_image(image, self._max_image_side).save(buf, format="JPEG", quality=90)
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        payload = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": self.user_prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                        },
                    ],
                },
            ],
            "max_tokens": self._max_tokens,
        }
        if self._temperature is not None:
            payload["temperature"] = self._temperature

        from argus_lens.remote_gpu import remote_call  # noqa: PLC0415

        # Under an engine's caption, an Ollama iris serves is leased (ollama:<model>) and maybe placed elsewhere (#200).
        with remote_call("prose", self.model_id, self._base_url) as url:
            return _extract_content(self._remote.post_json("/chat/completions", payload, base_url=url))

    def unload(self) -> None:
        """Close the HTTP client and drop the reference."""
        if self._remote is not None:
            self._remote.unload()
            self._remote = None

    def is_available(self) -> bool:
        """Always configurable — an endpoint is always resolved (defaults to Ollama).

        Whether the server is actually reachable is only known at call time.
        """
        return True

    def availability_reason(self) -> str | None:
        """Return None; this backend is always considered configurable."""
        return None
