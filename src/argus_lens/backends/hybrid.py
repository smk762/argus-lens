"""Hybrid pipeline — combines a tag backend + a prose backend with redundancy filtering."""

from __future__ import annotations

import contextlib

from PIL import Image

from argus_lens.assembly.filtering import filter_redundant_clauses
from argus_lens.backends.base import CaptionBackend
from argus_lens.backends.output import BackendOutput


class HybridPipeline(CaptionBackend):
    """Two-stage hybrid captioner: tag backend + prose backend.

    Stage 1 runs the *tag_backend* (e.g. WD14) to produce structured tags.
    Stage 2 runs the *prose_backend* (e.g. Florence-2, OpenAI) to produce
    a prose description.  Clauses in the prose that duplicate tag content
    are automatically removed before merging.

    This works with any combination of local and cloud backends.
    """

    name = "hybrid"
    style = "photo"

    def __init__(
        self,
        tag_backend: CaptionBackend,
        prose_backend: CaptionBackend,
    ) -> None:
        """Wire up the two sub-backends."""
        self._tag = tag_backend
        self._prose = prose_backend

    @property
    def requires_gpu(self) -> bool:
        """True if either stage needs the GPU. Read late: WD14's answer depends on the device :meth:`load` got."""
        return self._tag.requires_gpu or self._prose.requires_gpu

    @property
    def tag_backend(self) -> CaptionBackend:
        """The stage whose output is the tags."""
        return self._tag

    @property
    def prose_backend(self) -> CaptionBackend:
        """The stage whose output is the prose."""
        return self._prose

    def load(self, device: str = "auto") -> None:
        """Forward the device to both sub-backends; if the prose stage fails, the tag stage is unloaded again."""
        self._tag.load(device)
        try:
            self._prose.load(device)
        except BaseException:
            with contextlib.suppress(Exception):  # the load error is the one to report
                self._tag.unload()
            raise

    @property
    def models_evicted(self) -> bool:
        """Whether either stage's model was freed behind its back."""
        return self._tag.models_evicted or self._prose.models_evicted

    @property
    def holds_models(self) -> bool:
        """Whether either stage still holds a model :meth:`unload` would free."""
        return self._tag.holds_models or self._prose.holds_models

    def caption_image(self, image: Image.Image) -> str:
        """Run both stages and merge tags with redundancy-filtered prose."""
        tags = self._tag.caption_image(image)
        prose = self._prose.caption_image(image)
        filtered = filter_redundant_clauses(prose, tags) if prose and tags else prose
        parts = [p for p in [tags, filtered] if p]
        return ", ".join(parts)

    def annotate_image(self, image: Image.Image) -> BackendOutput:
        """Tags from the tag stage (scores kept, e.g. RAM++/WD14) plus the prose stage's prose (#57)."""
        tagged = self._tag.annotate_image(image)
        described = self._prose.annotate_image(image)
        return BackendOutput(
            tags=tagged.tags,
            prose=described.prose or described.to_caption_string(),
            raw={"tag_backend": self._tag.name, "prose_backend": self._prose.name},
        )

    def caption_image_split(self, image: Image.Image) -> tuple[str, str]:
        """Return ``(tags, prose)`` separately for structured assembly.

        Device placement is configured once via :meth:`load`, which forwards
        the device to both sub-backends; inference itself is device-free.
        """
        tags = self._tag.caption_image(image)
        prose = self._prose.caption_image(image)
        return tags, prose

    def prefetch(self) -> None:
        """Fetch both sub-backends' weights, outside the GPU lease (#64)."""
        self._tag.prefetch()
        self._prose.prefetch()

    def unload(self) -> None:
        """Unload both sub-backends; the prose stage is unloaded even if the tag stage's unload raises."""
        try:
            self._tag.unload()
        finally:
            self._prose.unload()

    def is_available(self) -> bool:
        """Return True only if both sub-backends are available."""
        return self._tag.is_available() and self._prose.is_available()

    def availability_reason(self) -> str | None:
        """Combine the sub-backend reasons, labelling which stage is blocked."""
        tag_reason = self._tag.availability_reason()
        prose_reason = self._prose.availability_reason()
        if tag_reason and prose_reason:
            return f"Tag backend: {tag_reason}; Prose backend: {prose_reason}"
        return tag_reason or prose_reason
