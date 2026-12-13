"""VQA verifier over any OpenAI-compatible vision endpoint (Ollama, vLLM, ...).

Routes a pointed question ("what colour is the dress?") to a served vision
model and parses the one-word answer. The call goes through cortex's
``RemoteBackend`` (``httpx``, a core dep), so it runs without torch and reuses
infrastructure you already host.
"""

from __future__ import annotations

import base64
import io
from typing import TYPE_CHECKING

from argus_cortex.backends import RemoteBackend, RemoteProvider

from argus_lens.reconcile.questions import answer_budget, build_question, parse_answer
from argus_lens.reconcile.types import Verdict

if TYPE_CHECKING:
    from PIL import Image

    from argus_lens.reconcile.types import AttributeDispute

_DEFAULT_BASE_URL = "http://localhost:11434/v1"


def encode_data_url(image: Image.Image) -> str:
    """Encode a PIL image as a ``data:image/png;base64,...`` URL."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class VisionChat(RemoteBackend):
    """One-image chat completions against an OpenAI-compatible server.

    The transport is cortex's :class:`argus_cortex.backends.RemoteBackend`, so
    the reconcile verifier and the eval judge share its client, its retry rule
    (a POST is re-sent only when it never reached the server) and its single
    error type, :class:`argus_cortex.backends.BackendError`. The request shape
    and the answer parsing are lens's.
    """

    name = "openai-compat"

    def __init__(self, base_url: str = _DEFAULT_BASE_URL, *, api_key: str | None = None, timeout: float = 30.0) -> None:
        """Address *base_url* (the ``/v1`` root); nothing connects until the first question."""
        super().__init__(base_url, api_key=api_key, timeout=timeout, provider=RemoteProvider.OPENAI_COMPAT)

    def ask(
        self,
        model_id: str,
        image_url: str,
        prompt: str,
        *,
        max_tokens: int = 10,
        attempts: int = 3,
        base_url: str | None = None,
    ) -> str:
        """POST one image + prompt to ``/chat/completions``; return the answer text.

        *image_url* is a ``data:`` URL from :func:`encode_data_url`, so a caller asking
        several questions about one image encodes it once. Greedy (``temperature=0``).
        A server that returns no, empty, null, or non-text content yields ``""``; list-form
        content parts have their text fields joined. *attempts* caps
        how often a request that never reached the server is sent: each try can wait
        the full connect timeout, so a caller that is captioning live passes 1 (#184). *base_url* sends it
        to another server (a GPU lease's grant); None uses the configured one.
        """
        payload = {
            "model": model_id,
            "temperature": 0,
            "max_tokens": max_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                }
            ],
        }
        data = self.post_json("/chat/completions", payload, attempts=attempts, base_url=base_url)
        choices = data.get("choices") if isinstance(data, dict) else None
        choice = choices[0] if isinstance(choices, list) and choices else None
        message = choice.get("message") if isinstance(choice, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list):
            # Some OpenAI-compatible servers return content as typed parts; skip non-text parts.
            content = "".join(
                text for part in content if isinstance(part, dict) and isinstance(text := part.get("text"), str)
            )
        return content if isinstance(content, str) else ""


class OpenAICompatVQAVerifier:
    """Adjudicate disputes by asking a served OpenAI-compatible vision model."""

    name = "openai-compat"
    reads_text = True  # a "transcribe the text" question answers text claims

    def __init__(
        self,
        base_url: str = _DEFAULT_BASE_URL,
        model_id: str = "llama3.2-vision",
        api_key: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_id = model_id
        self.api_key = api_key
        self.timeout = timeout
        self._chat = VisionChat(self.base_url, api_key=api_key, timeout=timeout)

    def _ask(self, image: Image.Image, question: str, max_tokens: int = 10) -> str:
        """Ask one question about *image* and return the raw answer text.

        Tried once (#184): this runs mid-caption, where a blackholed host would
        otherwise cost three connect timeouts per dispute. A failed ask is a counted
        reconcile error and the prose stands, so a retry buys little.
        """
        from argus_lens.remote_gpu import remote_call  # noqa: PLC0415

        # Under an engine's caption, an Ollama iris serves is leased (ollama:<model>) for the question (#200).
        with remote_call("verify", self.model_id, self.base_url) as url:
            return self._chat.ask(
                self.model_id, encode_data_url(image), question, max_tokens=max_tokens, attempts=1, base_url=url
            )

    def verify(self, image: Image.Image, dispute: AttributeDispute) -> Verdict:
        """Ask the model and map its answer onto the palette/pose vocabulary."""
        answer = self._ask(image, build_question(dispute), answer_budget(dispute.kind))
        return Verdict(subject=dispute.subject, value=parse_answer(answer, dispute.kind), source=self.name)
