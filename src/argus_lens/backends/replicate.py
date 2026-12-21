"""Replicate backend — pay-per-run hosted model inference."""

from __future__ import annotations

import io
from collections.abc import Iterable
from typing import Any

from PIL import Image

from argus_lens.backends.base import CloudBackend


class ReplicateBackend(CloudBackend):
    """Replicate API backend.

    Runs any model with an image-to-text prediction endpoint on Replicate.
    """

    name = "replicate"
    style = "photo"
    env_var = "REPLICATE_API_TOKEN"
    estimated_cost_per_image = 0.003

    def __init__(
        self,
        api_key: str | None = None,
        model_id: str | None = None,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Store credentials; defer importing the replicate SDK to :meth:`load`."""
        super().__init__(api_key=api_key, model_id=model_id, system_prompt=system_prompt, **kwargs)
        self._client: Any = None
        self._run_ref: str | None = None

    @property
    def model_id(self) -> str:
        """Replicate model to run, defaulting to ``lucataco/florence-2-large``."""
        return self._model_id or "lucataco/florence-2-large"

    def load(self, device: str = "auto") -> None:
        """Import the replicate SDK and build a client authorised with this backend's key.

        The client is per instance, so an explicit ``api_key`` wins over ``REPLICATE_API_TOKEN``
        and the token is never exported to the process environment.
        """
        try:
            import replicate
        except ImportError as exc:
            raise ImportError("pip install argus-lens[replicate]") from exc
        self._client = replicate.Client(api_token=self.resolve_api_key())
        self._run_ref = None

    def caption_image(self, image: Image.Image) -> str:
        """Run a Replicate prediction on the JPEG-encoded image and return its text output."""
        if self._client is None:
            self.load()

        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="JPEG", quality=90)
        buf.seek(0)

        output = self._client.run(
            self._versioned_ref(),
            input={
                "image": buf,
                "prompt": self.system_prompt,
            },
        )

        return _output_text(output)

    def _versioned_ref(self) -> str:
        """``model_id`` as ``owner/name:version``, resolving a bare reference to its latest version once.

        Replicate runs a version-less ``owner/name`` only for its official models; a community model such as the
        default needs the version, so it is looked up rather than left to fail on every prediction.
        """
        if ":" in self.model_id:
            return self.model_id
        if self._run_ref is None:
            version = getattr(self._client.models.get(self.model_id), "latest_version", None)
            self._run_ref = f"{self.model_id}:{version.id}" if version is not None else self.model_id
        return self._run_ref

    def unload(self) -> None:
        """Drop the SDK client."""
        self._client = None
        self._run_ref = None


def _output_text(output: Any) -> str:
    """Flatten a Replicate prediction output into caption text.

    Language models stream tokens (a list or iterator) that carry their own spacing, so
    they are joined with ``""``. A dict output yields its text field (a dict without one is
    an error, not a caption of its repr); ``None`` (a prediction with no output) is an error too,
    and so is binary output (bytes, or a stream of anything but text, such as a file's chunks);
    anything else is stringified.
    """
    if output is None:
        raise ValueError("replicate prediction returned no output")
    if isinstance(output, str):
        text = output.strip()
    elif isinstance(output, dict):
        text = ""
        found = False
        for field in ("text", "caption", "output"):
            if isinstance(output.get(field), str):
                text = output[field].strip()
                found = True
                break
        if not found:
            raise ValueError(f"replicate output has no text field (keys: {sorted(output)})")
    elif isinstance(output, (bytes, bytearray, memoryview)):
        raise ValueError(f"replicate output is binary ({type(output).__name__}), not text")
    elif isinstance(output, Iterable):
        parts = list(output)
        wrong = next((type(p).__name__ for p in parts if not isinstance(p, str)), None)
        if wrong is not None:
            raise ValueError(f"replicate output streamed a {wrong}, not text")
        text = "".join(parts).strip()
    else:
        text = str(output).strip()
    if not text:
        raise ValueError("replicate prediction returned empty output")
    return text
